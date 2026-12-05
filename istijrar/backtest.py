"""Section 4.5: out-of-sample evaluation over 2022-2023 with parameters and bounds fixed.

Model values are converted to the payment date before they are compared with realized
settlements: the forecast of the settlement paid at T is E^Q[A_T] = V_t * exp(r_d (T - t)),
so that model and realized values refer to the same date (equation (24)).
"""
import numpy as np, pandas as pd
from . import config as C
from .model import Model, gbm_value
from .calibration import seasonal


def filter_states(daily, cal):
    """Kalman filter over the full sample with fixed parameters.

    Innovations above three predictive standard deviations are treated as jumps: the
    filter is updated with the innovation capped at the threshold, and the excess is
    returned as the spike state Z0 for a contract starting the next day.
    """
    p = cal["params"]; y = daily.values - seasonal(daily.index, cal["coef"])
    aL, aX = np.exp(-p.kL), np.exp(-p.kX)
    F = np.diag([aL, aX]); Q = np.diag([p.sL ** 2 * (1 - aL ** 2) / (2 * p.kL), p.sX ** 2 * (1 - aX ** 2) / (2 * p.kX)])
    s = np.zeros(2); Pm = np.diag([p.sL ** 2 / (2 * p.kL), p.sX ** 2 / (2 * p.kX)]); H = np.array([1.0, 1.0])
    states = []
    for yt in y:
        s = F @ s; Pm = F @ Pm @ F.T + Q
        v = yt - p.theta - H @ s; S = H @ Pm @ H; c = C.JUMP_THRESHOLD * np.sqrt(S)
        K = Pm @ H / S; s = s + K * min(v, c); Pm = Pm - np.outer(K, H @ Pm)
        states.append((s[0], s[1], (v - c) if v > c else 0.0))
    return states


def undiscounted(v):
    """Values at the payment date T (forecast of the settlement) from values discounted to t."""
    return {k: (x / v["disc"] if k in ("VA", "VC", "VF", "V") else x) for k, x in v.items()}


def run(daily, cal, Sl, Su, sigma_gbm, starts=None, npaths=C.BACKTEST_PATHS_WEEKLY, r=C.R_ANNUAL):
    states = filter_states(daily, cal); N = C.HORIZON; taus = np.arange(1, N + 1)
    test_idx = np.where(daily.index >= C.EVALUATION_START)[0]
    if starts is None:
        starts = [i for i in test_idx if i + N <= len(daily)][::C.BACKTEST_STEP_DAYS]
    else:
        starts = [int(np.where(daily.index == pd.Timestamp(q))[0][0]) for q in starts]
    rng = np.random.default_rng(C.SEED_BACKTEST); rows = []
    for i in starts:
        st0 = states[i - 1]; fs = seasonal(daily.index[i:i + N], cal["coef"]); Pw = daily.values[i:i + N]
        m = Model(cal["params"], fs)
        v = undiscounted(m.value(st0, Sl, Su, taus, r))
        v0 = undiscounted(Model(cal["params"].with_(lam=0.0), fs).value(st0, Sl, Su, taus, r))
        g = undiscounted(gbm_value(daily.values[i - 1], Sl, Su, taus, sigma_gbm, r))
        sim = np.clip(m.simulate(st0, N, npaths, rng=rng), Sl, Su).mean(1)
        z = rng.standard_normal((npaths, N))
        lg = np.log(daily.values[i - 1]) + np.cumsum((r / 365 - sigma_gbm ** 2 / 2) + sigma_gbm * z, axis=1)
        gsim = np.clip(np.exp(lg), Sl, Su).mean(1)
        rows.append(dict(start=daily.index[i].date(), real_A=Pw.mean(), real_V=np.clip(Pw, Sl, Su).mean(),
                         real_C=np.maximum(Pw - Su, 0).mean(), real_F=np.maximum(Sl - Pw, 0).mean(),
                         model_V=v["V"], model_C=v["VC"], model_F=v["VF"], nojump_V=v0["V"], nojump_C=v0["VC"],
                         gbm_V=g["V"], gbm_C=g["VC"],
                         model_lo=np.quantile(sim, .05), model_hi=np.quantile(sim, .95),
                         gbm_lo=np.quantile(gsim, .05), gbm_hi=np.quantile(gsim, .95)))
    return pd.DataFrame(rows)


def accuracy(bt):
    """Table 6, Panel A: equations (24)-(25)."""
    out = {}
    for name, col, lo, hi in [("Calibrated model", "model_V", "model_lo", "model_hi"),
                              ("Without jumps", "nojump_V", None, None), ("GBM", "gbm_V", "gbm_lo", "gbm_hi")]:
        e = bt[col] - bt["real_V"]
        cov = ((bt["real_V"] >= bt[lo]) & (bt["real_V"] <= bt[hi])).mean() if lo else np.nan
        out[name] = dict(Bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(), Coverage=cov)
    return pd.DataFrame(out).T
