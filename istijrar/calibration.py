"""Section 3.6: seasonality, jump identification, Kalman-filter estimation and spike component."""
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize, least_squares
from . import config as C
from .model import Params


# ---------- Seasonal function, equation (2) ----------
def season_design(index):
    """Centred day-of-week dummies (Tuesday-Sunday) and two annual harmonics; no intercept."""
    idx = pd.DatetimeIndex(index)
    dow = idx.dayofweek.values; doy = idx.dayofyear.values.astype(float)
    D = [(dow == d).astype(float) - 1 / 7 for d in range(1, 7)]
    for h in (1, 2):
        D += [np.cos(2 * np.pi * h * doy / 365.25), np.sin(2 * np.pi * h * doy / 365.25)]
    return np.column_stack(D)


def seasonal(index, coef):
    """f(t) at the given dates; coef[0] is the intercept, which is not part of f."""
    return season_design(index) @ np.asarray(coef)[1:]


# ---------- Step 1: jump identification ----------
def identify_jumps(s, thr=C.JUMP_THRESHOLD, max_iter=100):
    P = s.values; D = season_design(s.index); n = len(P)
    Z = np.column_stack([np.ones(n), D])
    jump = np.zeros(n, bool)
    for _ in range(max_iter):
        coef = np.linalg.lstsq(Z[~jump], P[~jump], rcond=None)[0]
        X = P - D @ coef[1:]                                   # deseasonalised price
        x0, x1 = X[:-1], X[1:]
        ok = ~(jump[:-1] | jump[1:])
        b, a = np.polyfit(x0[ok], x1[ok], 1)                   # AR(1): x1 = a + b x0
        e = x1 - (a + b * x0)
        sd = e[ok].std(ddof=2)
        new = np.zeros(n, bool); new[1:] = e > thr * sd
        if (new == jump).all():
            break
        jump = new
    return dict(coef=coef, X=X, jump=jump, resid=e, ar_a=a, ar_b=b)


# ---------- Step 2: two-factor diffusion by Kalman-filter maximum likelihood ----------
def acf_start_values(X, jump, max_lag=C.ACF_MAX_LAG):
    """Two-exponential fit to the autocovariance of the jump-filtered series (starting values)."""
    x = X.astype(float).copy(); x[jump] = np.nan
    mu = np.nanmean(x); x = x - mu
    H = np.arange(0, max_lag + 1)
    ac = np.array([np.nanmean(x[:len(x) - h] * x[h:]) for h in H])
    res = lambda q: (q[0] * np.exp(-q[1] * H[1:]) + q[2] * np.exp(-q[3] * H[1:]) - ac[1:]) / ac[0]
    s1, k1, s2, k2 = least_squares(res, [ac[0] * .5, .5, ac[0] * .5, .02],
                                   bounds=([0, .05, 0, 1e-4], [np.inf, 10, np.inf, .5])).x
    return dict(mu=mu, var0=ac[0], acf=ac / ac[0], s_fast=s1, k_fast=k1, s_slow=s2, k_slow=k2)


def kalman_loglik(par, y, return_states=False):
    """Exact Gaussian log-likelihood of y_t = theta + L_t + X_t + e_t, e_t ~ N(0, me^2),
    with (L, X) the daily-sampled OU factors started from their stationary distribution.
    Missing observations (NaN) are skipped. par = (theta, kL, sL, kX, sX, me)."""
    theta, kL, sL, kX, sX, me = par
    aL, aX = np.exp(-kL), np.exp(-kX)
    F = np.diag([aL, aX]); Q = np.diag([sL ** 2 * (1 - aL ** 2) / (2 * kL), sX ** 2 * (1 - aX ** 2) / (2 * kX)])
    s = np.zeros(2); P = np.diag([sL ** 2 / (2 * kL), sX ** 2 / (2 * kX)]); H = np.array([1.0, 1.0])
    ll = 0.0; states = np.empty((len(y), 2))
    for t, yt in enumerate(y):
        if t > 0:
            s = F @ s; P = F @ P @ F.T + Q
        if not np.isnan(yt):
            v = yt - theta - H @ s; S = H @ P @ H + me ** 2
            K = P @ H / S; s = s + K * v; P = P - np.outer(K, H @ P)
            ll += -0.5 * (np.log(2 * np.pi * S) + v * v / S)
        states[t] = s
    return (ll, states) if return_states else ll


def _unpack(q):
    return (q[0], np.exp(q[1]), np.exp(q[2]), np.exp(q[3]), np.exp(q[4]), np.exp(q[5]))


def estimate_diffusion(X, jump, acf0, hessian=True):
    y = X.astype(float).copy(); y[jump] = np.nan; y[np.r_[False, jump[:-1]]] = np.nan
    kL0, kX0 = acf0["k_slow"], acf0["k_fast"]
    q0 = [acf0["mu"], np.log(kL0), np.log(np.sqrt(2 * kL0 * acf0["s_slow"])),
          np.log(kX0), np.log(np.sqrt(2 * kX0 * acf0["s_fast"])),
          np.log(np.sqrt(max(acf0["var0"] - acf0["s_fast"] - acf0["s_slow"], 1e-4 * acf0["var0"])))]
    nll = lambda q: -kalman_loglik(_unpack(q), y)
    r = minimize(nll, q0, method="Nelder-Mead", options=dict(maxiter=20000, maxfev=20000, xatol=1e-8, fatol=1e-9))
    r = minimize(nll, r.x, method="BFGS")
    par = np.array(_unpack(r.x))
    ll, st = kalman_loglik(par, y, return_states=True)
    se = dict(theta=np.nan, kL=np.nan, sL=np.nan, kX=np.nan, sX=np.nan)
    if hessian:                                   # numerical Hessian in the natural parameters
        f = lambda p: -kalman_loglik(p, y); k = len(par); Hm = np.empty((k, k)); h = 1e-4 * np.maximum(np.abs(par), 1e-2)
        for i in range(k):
            for j in range(i, k):
                ei = np.zeros(k); ej = np.zeros(k); ei[i] = h[i]; ej[j] = h[j]
                Hm[i, j] = Hm[j, i] = (f(par + ei + ej) - f(par + ei - ej) - f(par - ei + ej) + f(par - ei - ej)) / (4 * h[i] * h[j])
        cov = np.linalg.inv(Hm); sd = np.sqrt(np.abs(np.diag(cov)))
        se = dict(theta=sd[0], kL=sd[1], sL=sd[2], kX=sd[3], sX=sd[4])
    return dict(theta=par[0], kL=par[1], sL=par[2], kX=par[3], sX=par[4], meas_err=par[5],
                loglik=ll, se=se, L_end=st[-1, 0], X_end=st[-1, 1])


# ---------- Step 3: spike component ----------
def estimate_spikes(step1):
    X, jump, e, a, b = step1["X"], step1["jump"], step1["resid"], step1["ar_a"], step1["ar_b"]
    n = len(X)
    lam = jump.sum() / (n - 1)
    excess = e[jump[1:]]                                        # jump-day excess over AR prediction
    # daily persistence: decay of the excess from the jump day to the next day
    k, th = -np.log(b), a / (1 - b)
    idx = np.where(jump)[0]; idx = idx[(idx > 0) & (idx < n - 1)]
    pairs = np.array([(X[i] - th - (X[i - 1] - th) * np.exp(-k), X[i + 1] - th - (X[i - 1] - th) * np.exp(-2 * k))
                      for i in idx if not jump[i + 1]])
    rho = (pairs[:, 1] * pairs[:, 0]).sum() / (pairs[:, 0] ** 2).sum()
    # jump sizes: two-component exponential mixture by maximum likelihood
    def nll(q):
        w = 1 / (1 + np.exp(-q[0])); e1, e2 = np.exp(q[1]), np.exp(q[2])
        return -np.sum(np.log(w / e1 * np.exp(-excess / e1) + (1 - w) / e2 * np.exp(-excess / e2)))
    r = minimize(nll, [0.0, np.log(80), np.log(500)], method="Nelder-Mead", options=dict(maxiter=5000))
    w = 1 / (1 + np.exp(-r.x[0])); eta1, eta2 = np.exp(r.x[1:])
    ll_mix = -r.fun
    ll_single = np.sum(stats.expon(scale=excess.mean()).logpdf(excess))
    return dict(lam=lam, rho=rho, w=w, eta1=eta1, eta2=eta2, n_jumps=int(jump.sum()),
                jump_mean=excess.mean(), LR=2 * (ll_mix - ll_single))


def calibrate(est, thr=C.JUMP_THRESHOLD, hessian=True):
    s1 = identify_jumps(est, thr=thr)
    acf0 = acf_start_values(s1["X"], s1["jump"])
    diff = estimate_diffusion(s1["X"], s1["jump"], acf0, hessian=hessian)
    spk = estimate_spikes(s1)
    params = Params(theta=diff["theta"], kL=diff["kL"], sL=diff["sL"], kX=diff["kX"], sX=diff["sX"],
                    lam=spk["lam"], rho=spk["rho"], w=spk["w"], eta1=spk["eta1"], eta2=spk["eta2"])
    return dict(params=params, coef=s1["coef"], jump=s1["jump"], acf=acf0, diffusion=diff, spikes=spk,
                state_end=(diff["L_end"], diff["X_end"], 0.0))
