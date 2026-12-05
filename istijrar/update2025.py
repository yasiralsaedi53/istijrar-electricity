"""Extension to December 2025 (Sections 3.1, 3.7 and 4.6): second evaluation period
(July 2023 - December 2025) and re-estimation of the main results on recent windows.

Data after 27 June 2023 come from an hourly NEM file (columns Timestamp, Region, ..., Price),
in which each timestamp marks the BEGINNING of the hour and Price is the average of the
5-minute regional reference prices in that hour. Over the overlap (January 2022 - June 2023)
daily averages built from this file match the AEMO series (mean absolute difference
0.57 AUD/MWh; one larger difference on 13 June 2022, the first day of the market suspension).
"""
import numpy as np, pandas as pd
from scipy import stats
from . import config as C
from .data import load_daily_prices
from .model import Model
from .calibration import calibrate, seasonal
from .backtest import filter_states, undiscounted

HOURLY_FILE = C.DATA_DIR / "hourly" / "NEM_MASTER_HOURLY_2022_2025.csv"
SPLICE_AFTER = "2023-06-27"          # last day of the AEMO interval files
EVAL2_START, EVAL2_END = "2023-07-01", "2025-12-31"
PRE2_START, PRE2_END = "2019-07-01", "2023-06-30"     # 4-year window before the second evaluation period
RECENT_START, RECENT_END = "2022-01-01", "2025-12-31"  # most recent 4 years
POST_START = "2023-07-01"                               # post-crisis window
R_JUL2023, R_DEC2025 = 0.041, 0.036                     # RBA cash rate targets


def load_hourly_daily(region="NSW1"):
    h = pd.read_csv(HOURLY_FILE)
    h = h[h["Region"] == region].copy()
    h["ts"] = pd.to_datetime(h["Timestamp"], format="%d/%m/%Y %H:%M")
    s = h.set_index("ts")["Price"].sort_index()
    d = s.groupby(s.index.floor("D")).mean().rename("P"); d.index.name = "date"
    return d


def load_extended_daily():
    a = load_daily_prices(); h = load_hourly_daily()
    out = pd.concat([a[:SPLICE_AFTER], h[pd.Timestamp(SPLICE_AFTER) + pd.Timedelta(days=1):]])
    return out[~out.index.duplicated()].asfreq("D")


def overlap_check():
    a = load_daily_prices(); h = load_hourly_daily()
    j = pd.concat([a.rename("aemo"), h.rename("hourly")], axis=1).dropna(); e = j["hourly"] - j["aemo"]
    return dict(days=len(j), mean_abs_diff=e.abs().mean(), max_abs_diff=e.abs().max(),
                date_max=str(e.abs().idxmax().date()), days_above_1=int((e.abs() > 1).sum()))


def window_results(daily, start, end, contract_start, r, neutral=False):
    """Calibrate on [start, end], set percentile bounds there, value a 90-day contract from contract_start,
    at the filtered state (default) or at the neutral state L = X = Z = 0."""
    est = daily[start:end]
    cal = calibrate(est, hessian=False); p = cal["params"]
    Sl, Su = est.quantile(C.LOWER_PCT), est.quantile(C.UPPER_PCT)
    fs = seasonal(pd.date_range(contract_start, periods=C.HORIZON), cal["coef"]); taus = np.arange(1, C.HORIZON + 1)
    state = (0.0, 0.0, 0.0) if neutral else filter_states(daily[:end], cal)[-1]
    m = Model(p, fs); v = m.value(state, Sl, Su, taus, r)
    v0 = Model(p.with_(lam=0.0), fs).value(state, Sl, Su, taus, r)
    Sl_star = m.balanced_lower_bound(state, Su, taus, r)
    return dict(window=f"{start} to {end}", Sl=Sl, Su=Su, lam_per_year=p.lam * 365.25, mean_jump=p.mean_jump,
                state_L=state[0], state_X=state[1], VA=v["VA"], VC=v["VC"], VF=v["VF"], Delta=v["VC"] - v["VF"],
                VC_nojump=v0["VC"], Sl_star=Sl_star, Sl_star_pct=(est.values < Sl_star).mean() * 100)


def second_evaluation(daily, Sl, Su, recalibrate, window_years=4, npaths=C.BACKTEST_PATHS_WEEKLY, seed=C.SEED_BACKTEST, r=R_JUL2023):
    """Weekly 90-day contracts from EVAL2_START, bounds fixed. recalibrate=False: parameters estimated once
    on the PRE2 window; True: re-estimated each quarter. Model values are taken at the payment date."""
    N = C.HORIZON; taus = np.arange(1, N + 1)
    idx = np.where(daily.index >= EVAL2_START)[0]
    starts = [i for i in idx if i + N <= len(daily)][::C.BACKTEST_STEP_DAYS]
    rng = np.random.default_rng(seed); rows = []; cache = {}
    for i in starts:
        d0 = daily.index[i]
        q = pd.Timestamp(d0.year, 3 * ((d0.month - 1) // 3) + 1, 1) if recalibrate else pd.Timestamp(EVAL2_START)
        if q not in cache:
            cal = calibrate(daily[q - pd.DateOffset(years=window_years): q - pd.Timedelta(days=1)], hessian=False)
            cache[q] = (cal, filter_states(daily, cal))
        cal, states = cache[q]
        st0 = states[i - 1]; fs = seasonal(daily.index[i:i + N], cal["coef"]); Pw = daily.values[i:i + N]
        m = Model(cal["params"], fs); v = undiscounted(m.value(st0, Sl, Su, taus, r))
        v0 = undiscounted(Model(cal["params"].with_(lam=0.0), fs).value(st0, Sl, Su, taus, r))
        sim = np.clip(m.simulate(st0, N, npaths, rng=rng), Sl, Su).mean(1)
        rows.append(dict(start=d0.date(), real_A=Pw.mean(), real_V=np.clip(Pw, Sl, Su).mean(),
                         real_C=np.maximum(Pw - Su, 0).mean(), real_F=np.maximum(Sl - Pw, 0).mean(),
                         model_V=v["V"], model_C=v["VC"], model_F=v["VF"], nojump_V=v0["V"],
                         model_lo=np.quantile(sim, .05), model_hi=np.quantile(sim, .95)))
    return pd.DataFrame(rows)


def accuracy(bt):
    e = bt["model_V"] - bt["real_V"]; e0 = bt["nojump_V"] - bt["real_V"]
    return dict(n=len(bt), Bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(),
                RMSE_nojump=np.sqrt((e0 ** 2).mean()),
                Coverage=((bt["real_V"] >= bt["model_lo"]) & (bt["real_V"] <= bt["model_hi"])).mean(),
                mean_model_C=bt["model_C"].mean(), mean_real_C=bt["real_C"].mean(),
                realized_Delta=(bt["real_C"] - bt["real_F"]).mean())


def describe(x):
    x = np.asarray(x, float)
    return {"Observations": len(x), "Mean": x.mean(), "Median": np.median(x), "Standard deviation": x.std(ddof=1),
            "Minimum": x.min(), "Maximum": x.max(), "Skewness": stats.skew(x), "Excess kurtosis": stats.kurtosis(x),
            "10th percentile": np.quantile(x, .1), "95th percentile": np.quantile(x, .95)}
