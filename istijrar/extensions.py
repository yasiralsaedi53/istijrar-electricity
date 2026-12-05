"""Further analyses: risk under conventional and balanced bounds (Table 4), Corollary 2 check,
dependence-robust out-of-sample inference, matched GBM benchmarks and alternative jump-size
distributions (Sections 4.2-4.5)."""
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize, brentq
from . import config as C
from .model import Model, gbm_value
from .calibration import identify_jumps


# ---------- settlement risk under conventional and balanced bounds (Table 4) ----------
def risk_profiles(model, state, bounds, disc, batches=C.MC_BATCHES, paths=C.MC_PATHS, seed0=C.SEED_MC_JUMPS):
    """Per-path statistics for several bound pairs from the same simulated paths (batched)."""
    acc = {k: {q: [] for q in ["Ab", "C", "F", "up", "dn"]} for k in bounds}
    for s in range(batches):
        P = model.simulate(state, C.HORIZON, paths, seed=seed0 + s)
        for k, (Sl, Su) in bounds.items():
            if Sl is None:
                acc[k]["Ab"].append(P.mean(1)); continue
            acc[k]["Ab"].append(np.clip(P, Sl, Su).mean(1))
            acc[k]["C"].append(np.maximum(P - Su, 0).mean(1)); acc[k]["F"].append(np.maximum(Sl - P, 0).mean(1))
            acc[k]["up"].append((P > Su).sum(1)); acc[k]["dn"].append((P < Sl).sum(1))
        del P
    return {k: risk_profile({q: np.concatenate(v) for q, v in a.items() if v}, disc) for k, a in acc.items()}


def risk_profile(a, disc):
    Ab = a["Ab"]
    hi = lambda x: x[x >= np.quantile(x, .95)].mean(); lo = lambda x: x[x <= np.quantile(x, .05)].mean()
    out = dict(V=disc * Ab.mean(), SD=Ab.std(), CVaR95_buyer=hi(Ab), CVaR5_supplier=lo(Ab),
               P99=np.quantile(Ab, .99), Max=Ab.max())
    if "C" in a:
        Cp, Fp, T = a["C"], a["F"], a["C"] - a["F"]          # T: realized net transfer to the buyer
        out.update(VC=disc * Cp.mean(), VF=disc * Fp.mean(), Delta=disc * T.mean(),
                   p_upper=(a["up"] > 0).mean(), days_upper=a["up"].mean(),
                   p_lower=(a["dn"] > 0).mean(), days_lower=a["dn"].mean(),
                   P_buyer_gains=(T > 0).mean(), P_supplier_gains=(T < 0).mean(),
                   T_q05=np.quantile(T, .05), T_median=np.median(T), T_q95=np.quantile(T, .95),
                   ES95_C=hi(Cp), ES95_F=hi(Fp))
    return out


# ---------- Corollary 2: dS_l*/dpi = 1 + sum Q(S>S_u) / sum Q(S<S_l*) ----------
def tail_probs(model, state, K, taus, h=0.01):
    """sum_i Q(S_i > K) from -dE[(S-K)^+]/dK (central difference on the analytical call)."""
    return sum(-(model.call(K - fj + h, state, t) - model.call(K - fj - h, state, t)) / (2 * h)
               for fj, t in zip(model.fseas, taus))


def premium_slope(p, fs, state, Su, taus, r, Sl_star, d=1.0):
    m = Model(p, fs); N = len(taus)
    q_up = tail_probs(m, state, Su, taus); q_dn = N - tail_probs(m, state, Sl_star, taus)
    s_plus = Model(p.with_(theta=p.theta + d), fs).balanced_lower_bound(state, Su, taus, r)
    s_minus = Model(p.with_(theta=p.theta - d), fs).balanced_lower_bound(state, Su, taus, r)
    return dict(days_cap_binds=q_up, days_floor_binds=q_dn, predicted_slope=1 + q_up / q_dn,
                numerical_slope=(s_plus - s_minus) / (2 * d))


# ---------- dependence-robust out-of-sample inference ----------
def nonoverlapping(bt, step=13):
    """All 13 non-overlapping subsets of the weekly contracts (starts 91 days apart)."""
    rows = []
    for off in range(step):
        b = bt.iloc[off::step]
        rows.append(dict(offset=off, n=len(b), RMSE=np.sqrt(((b["model_V"] - b["real_V"]) ** 2).mean()),
                         RMSE_nojump=np.sqrt(((b["nojump_V"] - b["real_V"]) ** 2).mean()),
                         RMSE_gbm=np.sqrt(((b["gbm_V"] - b["real_V"]) ** 2).mean()) if "gbm_V" in b else np.nan))
    return pd.DataFrame(rows)


def block_bootstrap_ci(bt, block=13, B=10_000, seed=3):
    """Circular moving-block bootstrap (block = 13 weekly starts = 91 days)."""
    rng = np.random.default_rng(seed); n = len(bt)
    e = (bt["model_V"] - bt["real_V"]).values; e0 = (bt["nojump_V"] - bt["real_V"]).values
    inside = ((bt["real_V"] >= bt["model_lo"]) & (bt["real_V"] <= bt["model_hi"])).values.astype(float)
    nb = int(np.ceil(n / block)); S = []
    for _ in range(B):
        idx = (rng.integers(0, n, nb)[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        S.append([e[idx].mean(), np.sqrt((e[idx] ** 2).mean()), inside[idx].mean(),
                  np.sqrt((e0[idx] ** 2).mean()) - np.sqrt((e[idx] ** 2).mean())])
    S = np.array(S)
    point = [e.mean(), np.sqrt((e ** 2).mean()), inside.mean(), np.sqrt((e0 ** 2).mean()) - np.sqrt((e ** 2).mean())]
    names = ["Bias", "RMSE", "Coverage", "RMSE(no jumps) - RMSE(model)"]
    return pd.DataFrame({"Estimate": point, "CI low": np.quantile(S, .025, 0), "CI high": np.quantile(S, .975, 0)}, index=names)


def diebold_mariano(bt, other, lag=12):
    """DM test of equal squared-error loss, Newey-West variance with `lag` (overlap of 13 starts)."""
    d = ((bt[other] - bt["real_V"]) ** 2 - (bt["model_V"] - bt["real_V"]) ** 2).values
    n = len(d); dc = d - d.mean()
    lrv = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(lrv / n)
    h = lag + 1; stat_hln = stat * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return dict(mean_loss_diff=d.mean(), DM=stat, DM_adj=stat_hln, p_value=2 * stats.t.sf(abs(stat_hln), n - 1))


# ---------- matched GBM benchmark ----------
def gbm_avg_sd(S0, taus, sigma, r):
    t = np.asarray(taus, float); mu = r / 365 * t
    E2 = np.exp(mu[:, None] + mu[None, :] + sigma ** 2 * np.minimum(t[:, None], t[None, :]))
    return np.exp(-r * t[-1] / 365) * S0 * np.sqrt(E2.mean() - np.exp(mu).mean() ** 2)


def matched_gbm(est, cal, b, VA_model, sd_model, r=C.R_ANNUAL):
    """GBM started at the level that reproduces the model's V^A, with (i) the volatility of daily
    log changes on non-jump days and (ii) the volatility matching the model's settlement SD."""
    taus = b["taus"]; disc = np.exp(-r * taus[-1] / 365)
    S0 = VA_model / (disc * np.exp(r / 365 * taus).mean())
    lr = np.diff(np.log(est.values)); jump = cal["jump"]; ok = ~(jump[1:] | jump[:-1])
    rows = {}
    for name, sg in [("Non-jump volatility", lr[ok].std(ddof=1)),
                     ("Volatility matching settlement SD", brentq(lambda s: gbm_avg_sd(S0, taus, s, r) - sd_model, 1e-4, 2.0))]:
        v = gbm_value(S0, b["Sl"], b["Su"], taus, sg, r)
        rows[name] = dict(S0=S0, sigma=sg, VA=v["VA"], VC=v["VC"], VF=v["VF"], Delta=v["VC"] - v["VF"])
    return pd.DataFrame(rows).T


# ---------- alternative jump-size distributions ----------
def jump_excesses(est):
    s1 = identify_jumps(est); return s1["resid"][s1["jump"][1:]]


class SamplerModel(Model):
    """Model of Section 3 with an arbitrary jump-size sampler (for Monte Carlo valuation)."""
    def __init__(self, p, fseas, sampler):
        super().__init__(p, fseas); self.sampler = sampler

    def simulate(self, state, N, npaths, seed=None, rng=None):
        p = self.p; rng = rng if rng is not None else np.random.default_rng(seed)
        f = self.fseas
        L = np.full(npaths, float(state[0])); X = np.full(npaths, float(state[1])); Z = np.full(npaths, float(state[2]))
        aL, aX = np.exp(-p.kL), np.exp(-p.kX)
        dL = np.sqrt(p.sL ** 2 * (1 - aL ** 2) / (2 * p.kL)); dX = np.sqrt(p.sX ** 2 * (1 - aX ** 2) / (2 * p.kX))
        out = np.empty((npaths, N))
        for i in range(N):
            L = L * aL + dL * rng.standard_normal(npaths); X = X * aX + dX * rng.standard_normal(npaths); Z = Z * p.rho
            K = rng.poisson(p.lam, npaths)
            for k in range(1, K.max() + 1):
                idx = K >= k; Z[idx] += self.sampler(rng, idx.sum())
            out[:, i] = f[i] + p.theta + L + X + Z
        return out


def mc_values_and_balance(P, Sl, Su, disc):
    VC = disc * np.maximum(P - Su, 0).mean(); VF = disc * np.maximum(Sl - P, 0).mean()
    g = lambda l: disc * np.maximum(l - P, 0).mean() - VC
    return dict(VA=disc * P.mean(), VC=VC, VF=VF, Delta=VC - VF, Sl_star=brentq(g, 0.0, Su - 1e-3, xtol=1e-3))
