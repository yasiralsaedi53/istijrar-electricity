"""Section 4.4-4.5 robustness: mixture test, jump thresholds, risk premium, single-factor benchmark,
quarterly recalibration out of sample and parametric-bootstrap confidence intervals."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy import stats
from . import config as C
from .model import Model, Params
from .calibration import identify_jumps, calibrate, season_design, seasonal, kalman_loglik
from .backtest import filter_states, undiscounted


# ---------- jump-size mixture against a single exponential ----------
def _fit_mixture(x):
    def nll(q):
        w = 1 / (1 + np.exp(-q[0])); e1, e2 = np.exp(q[1]), np.exp(q[2])
        return -np.sum(np.log(w / e1 * np.exp(-x / e1) + (1 - w) / e2 * np.exp(-x / e2) + 1e-300))
    best = None
    m = x.mean()
    for q0 in ([0.0, np.log(80), np.log(500)], [1.5, np.log(0.6 * m), np.log(3 * m)], [2.5, np.log(0.5 * m), np.log(6 * m)]):
        r = minimize(nll, q0, method="Nelder-Mead", options=dict(maxiter=5000, xatol=1e-8, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return -best.fun


def mixture_tests(est, B=999, seed=1):
    s1 = identify_jumps(est); x = s1["resid"][s1["jump"][1:]]; n = len(x)
    ll1 = np.sum(stats.expon(scale=x.mean()).logpdf(x)); ll2 = _fit_mixture(x)
    LR = 2 * (ll2 - ll1)
    rng = np.random.default_rng(seed); LRb = np.empty(B)
    for b in range(B):
        xb = rng.exponential(x.mean(), n)
        LRb[b] = 2 * (_fit_mixture(xb) - np.sum(stats.expon(scale=xb.mean()).logpdf(xb)))
    return dict(n=n, LR=LR, p_bootstrap=(1 + np.sum(LRb >= LR)) / (B + 1),
                AIC_single=2 * 1 - 2 * ll1, AIC_mixture=2 * 3 - 2 * ll2,
                BIC_single=np.log(n) * 1 - 2 * ll1, BIC_mixture=np.log(n) * 3 - 2 * ll2)


# ---------- helpers ----------
def summary_values(params, coef, state, b, Su=None, Sl=None):
    Su = b["Su"] if Su is None else Su; Sl = b["Sl"] if Sl is None else Sl
    dates = pd.date_range(C.CONTRACT_START, periods=C.HORIZON); fs = seasonal(dates, coef)
    m = Model(params, fs); v = m.value(state, Sl, Su, b["taus"], C.R_ANNUAL)
    return dict(VA=v["VA"], VC=v["VC"], VF=v["VF"], V=v["V"], Delta=v["VC"] - v["VF"],
                Sl_star=m.balanced_lower_bound(state, Su, b["taus"], C.R_ANNUAL))


def state_on_actual(est, cal_b, jump_actual):
    """Kalman-filtered (L, X) at the end of the estimation period, on the ACTUAL data,
    with a (re-estimated) parameter set; jump days and the following day treated as missing."""
    p = cal_b["params"]
    y = est.values - season_design(est.index) @ cal_b["coef"][1:]
    y = y.astype(float).copy(); y[jump_actual] = np.nan; y[np.r_[False, jump_actual[:-1]]] = np.nan
    _, st = kalman_loglik([p.theta, p.kL, p.sL, p.kX, p.sX, cal_b["diffusion"]["meas_err"]], y, return_states=True)
    return (st[-1, 0], st[-1, 1], 0.0)


# ---------- jump-identification threshold ----------
def threshold_robustness(est, b, thresholds=(2.5, 3.0, 3.5)):
    rows = []
    for thr in thresholds:
        cal = calibrate(est, thr=thr, hessian=False); p = cal["params"]
        v = summary_values(p, cal["coef"], cal["state_end"], b)
        rows.append(dict(Threshold=f"{thr}σ", n_jumps=cal["spikes"]["n_jumps"], lam_per_year=p.lam * 365.25,
                         rho=p.rho, mean_jump=p.mean_jump, last_day_jump=bool(cal["jump"][-1]), **v))
    return pd.DataFrame(rows).set_index("Threshold")


# ---------- market price of risk ----------
def risk_premium(cal, b, premia=(-10.0, 0.0, 10.0)):
    rows = []
    for pi in premia:
        p = cal["params"].with_(theta=cal["params"].theta + pi)
        rows.append(dict(Premium=pi, **summary_values(p, cal["coef"], cal["state_end"], b)))
    return pd.DataFrame(rows).set_index("Premium")


# ---------- single-factor mean-reverting jump-diffusion ----------
def single_factor_params(est, cal):
    """One OU factor (AR(1) on non-jump days of the deseasonalised series) + the same spike component."""
    s1 = identify_jumps(est); b_ar, a_ar = s1["ar_b"], s1["ar_a"]
    X, jump = s1["X"], s1["jump"]; x0, x1 = X[:-1], X[1:]; ok = ~(jump[:-1] | jump[1:])
    e = x1 - (a_ar + b_ar * x0); sd = e[ok].std(ddof=2)
    k = -np.log(b_ar); th = a_ar / (1 - b_ar); sig = sd * np.sqrt(2 * k / (1 - b_ar ** 2))
    p = cal["params"]
    p1 = Params(theta=th, kL=1.0, sL=1e-8, kX=k, sX=sig, lam=p.lam, rho=p.rho, w=p.w, eta1=p.eta1, eta2=p.eta2)
    return p1, (0.0, X[-1] - th, 0.0), s1["coef"]


# ---------- quarterly recalibration out of sample ----------
def rolling_backtest(daily, Sl, Su, window_years=4, npaths=C.BACKTEST_PATHS_WEEKLY, seed=C.SEED_BACKTEST):
    N = C.HORIZON; taus = np.arange(1, N + 1)
    test_idx = np.where(daily.index >= C.EVALUATION_START)[0]
    starts = [i for i in test_idx if i + N <= len(daily)][::C.BACKTEST_STEP_DAYS]
    rng = np.random.default_rng(seed); rows = []; cache = {}
    for i in starts:
        d0 = daily.index[i]; q = pd.Timestamp(d0.year, 3 * ((d0.month - 1) // 3) + 1, 1)   # quarter start
        if q not in cache:                                                                      # recalibrate quarterly
            win = daily[q - pd.DateOffset(years=window_years): q - pd.Timedelta(days=1)]
            cal = calibrate(win, hessian=False)
            cache[q] = (cal, filter_states(daily, cal))
        cal, states = cache[q]
        st0 = states[i - 1]; fs = seasonal(daily.index[i:i + N], cal["coef"]); Pw = daily.values[i:i + N]
        m = Model(cal["params"], fs); v = undiscounted(m.value(st0, Sl, Su, taus, C.R_ANNUAL))
        sim = np.clip(m.simulate(st0, N, npaths, rng=rng), Sl, Su).mean(1)
        rows.append(dict(start=d0.date(), recal=q.date(), real_V=np.clip(Pw, Sl, Su).mean(), real_C=np.maximum(Pw - Su, 0).mean(),
                         model_V=v["V"], model_C=v["VC"], model_lo=np.quantile(sim, .05), model_hi=np.quantile(sim, .95)))
    return pd.DataFrame(rows)


def accuracy_rows(bt):
    e = bt["model_V"] - bt["real_V"]
    return dict(Bias=e.mean(), RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(),
                Coverage=((bt["real_V"] >= bt["model_lo"]) & (bt["real_V"] <= bt["model_hi"])).mean(),
                mean_model_C=bt["model_C"].mean(), mean_real_C=bt["real_C"].mean())


# ---------- parametric bootstrap ----------
def bootstrap_one(args):
    est, cal, b, rep = args
    try:
        n, burn = len(est), C.FIT_BURN_IN
        m = Model(cal["params"], np.concatenate([np.zeros(burn), seasonal(est.index, cal["coef"])]))
        path = m.simulate((0, 0, 0), n + burn, 1, seed=10_000 + rep)[0, burn:]
        sim = pd.Series(path, index=est.index)
        cal_b = calibrate(sim, hessian=False)
        state = state_on_actual(est, cal_b, cal["jump"])
        v = summary_values(cal_b["params"], cal_b["coef"], state, b)
        p = cal_b["params"]
        return dict(rep=rep, ok=True, lam=p.lam, rho=p.rho, mean_jump=p.mean_jump, theta=p.theta, **v)
    except Exception as ex:
        return dict(rep=rep, ok=False, err=str(ex)[:100])
