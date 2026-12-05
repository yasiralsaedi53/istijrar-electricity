"""Sections 4.1-4.4: fit check, valuation, verification, settlement risk and sensitivity."""
import numpy as np, pandas as pd
from scipy import stats
from . import config as C
from .model import Model, gbm_value
from .calibration import seasonal


def goodness_of_fit(est, cal):
    """Empirical statistics vs 300 simulated replications of the estimation period (Figure 2)."""
    n, burn = len(est), C.FIT_BURN_IN
    m = Model(cal["params"], np.concatenate([np.zeros(burn), seasonal(est.index, cal["coef"])]))
    sims = m.simulate((0, 0, 0), n + burn, C.FIT_REPLICATIONS, seed=C.SEED_FIT)[:, burn:]
    def st(x): return [x.mean(), np.median(x), x.std(), np.quantile(x, .1), np.quantile(x, .95), np.quantile(x, .99), stats.skew(x)]
    names = ["Mean", "Median", "Standard deviation", "10th percentile", "95th percentile", "99th percentile", "Skewness"]
    emp = st(est.values); S = np.array([st(p) for p in sims])
    table = pd.DataFrame({"Empirical": emp, "Simulated median": np.median(S, 0),
                          "Band 5%": np.quantile(S, .05, 0), "Band 95%": np.quantile(S, .95, 0)}, index=names)
    return table, sims


def baseline_setup(est, cal):
    Sl, Su = est.quantile(C.LOWER_PCT), est.quantile(C.UPPER_PCT)
    dates = pd.date_range(C.CONTRACT_START, periods=C.HORIZON)
    fs = seasonal(dates, cal["coef"]); taus = np.arange(1, C.HORIZON + 1)
    return dict(Sl=Sl, Su=Su, fs=fs, taus=taus, state=cal["state_end"])


def valuation(est, cal, b):
    """Table 3: calibrated model, no-jump model and GBM; balanced lower bound (Proposition 4)."""
    p = cal["params"]; r = C.R_ANNUAL
    m, m0 = Model(p, b["fs"]), Model(p.with_(lam=0.0), b["fs"])
    base = m.value(b["state"], b["Sl"], b["Su"], b["taus"], r)
    nojump = m0.value(b["state"], b["Sl"], b["Su"], b["taus"], r)
    sigma_gbm = np.diff(np.log(est.values)).std(ddof=1)
    gbm = gbm_value(est.iloc[-1], b["Sl"], b["Su"], b["taus"], sigma_gbm, r)
    Sl_star = m.balanced_lower_bound(b["state"], b["Su"], b["taus"], r)
    balanced = m.value(b["state"], Sl_star, b["Su"], b["taus"], r)
    pct = stats.percentileofscore(est.values, Sl_star)
    rows = {"Calibrated model": base, "Without jumps": nojump, "GBM": gbm}
    table = pd.DataFrame(rows).T.drop(columns="disc")
    table["Delta"] = table["VC"] - table["VF"]; table["delta"] = table["Delta"] / table["VA"]
    return dict(table=table, Sl_star=Sl_star, Sl_star_percentile=pct, balanced=balanced, sigma_gbm=sigma_gbm)


def _mc(model, b, seed0):
    disc = np.exp(-C.R_ANNUAL * C.HORIZON / 365)
    out = {k: [] for k in ["A", "Ab", "C", "F", "up", "dn", "dup", "ddn"]}
    for s in range(C.MC_BATCHES):
        P = model.simulate(b["state"], C.HORIZON, C.MC_PATHS, seed=seed0 + s)
        out["A"].append(P.mean(1)); out["Ab"].append(np.clip(P, b["Sl"], b["Su"]).mean(1))
        out["C"].append(np.maximum(P - b["Su"], 0).mean(1)); out["F"].append(np.maximum(b["Sl"] - P, 0).mean(1))
        out["up"].append((P > b["Su"]).any(1)); out["dn"].append((P < b["Sl"]).any(1))
        out["dup"].append((P > b["Su"]).sum(1)); out["ddn"].append((P < b["Sl"]).sum(1))
    out = {k: np.concatenate(v) for k, v in out.items()}
    return out, disc


def verification_and_risk(cal, b, val):
    """Analytical formulas vs 10^6 paths, and settlement risk (Table 4)."""
    p = cal["params"]; rows = []
    for label, pp, seed, analytic in [("Without jumps", p.with_(lam=0.0), C.SEED_MC_NOJUMPS, val["table"].loc["Without jumps"]),
                                      ("With jumps", p, C.SEED_MC_JUMPS, val["table"].loc["Calibrated model"])]:
        sims, disc = _mc(Model(pp, b["fs"]), b, seed)
        for key, x in [("VA", sims["A"]), ("V", sims["Ab"]), ("VC", sims["C"]), ("VF", sims["F"])]:
            rows.append(dict(Case=label, Quantity=key, Analytical=analytic[key],
                             MonteCarlo=disc * x.mean(), CI95=1.96 * disc * x.std() / np.sqrt(len(x))))
        if label == "With jumps":
            jump_sims = sims
    ver = pd.DataFrame(rows)
    A, Ab = jump_sims["A"], jump_sims["Ab"]
    hi = lambda x: x[x >= np.quantile(x, .95)].mean(); lo = lambda x: x[x <= np.quantile(x, .05)].mean()
    risk = pd.DataFrame({"Unbounded": [A.std(), hi(A), np.quantile(A, .99), A.max(), lo(A)],
                         "Bounded": [Ab.std(), hi(Ab), np.quantile(Ab, .99), Ab.max(), lo(Ab)]},
                        index=["Standard deviation", "CVaR95 (buyer)", "99th percentile", "Maximum", "CVaR5 (supplier)"])
    risk["Change"] = risk["Bounded"] / risk["Unbounded"] - 1
    activation = dict(p_upper=jump_sims["up"].mean(), days_upper=jump_sims["dup"].mean(),
                      p_lower=jump_sims["dn"].mean(), days_lower=jump_sims["ddn"].mean())
    return ver, risk, activation, jump_sims


def sensitivity(cal, b):
    """Figure 5: one input changed at a time; analytical formulas (no sampling noise)."""
    p = cal["params"]; r = C.R_ANNUAL
    scen = [("Baseline", p, b["Sl"], b["Su"]),
            ("Jump intensity +20%", p.with_(lam=p.lam * 1.2), b["Sl"], b["Su"]),
            ("Jump intensity -20%", p.with_(lam=p.lam * 0.8), b["Sl"], b["Su"]),
            ("Fast-factor volatility +15%", p.with_(sX=p.sX * 1.15), b["Sl"], b["Su"]),
            ("Fast-factor volatility -15%", p.with_(sX=p.sX * 0.85), b["Sl"], b["Su"]),
            ("Share of severe jumps x2", p.with_(w=1 - 2 * (1 - p.w)), b["Sl"], b["Su"]),
            ("Spike persistence x2", p.with_(rho=2 * p.rho), b["Sl"], b["Su"]),
            ("Upper bound +10%", p, b["Sl"], b["Su"] * 1.1),
            ("Upper bound -10%", p, b["Sl"], b["Su"] * 0.9)]
    rows = []
    for name, pp, Sl, Su in scen:
        m = Model(pp, b["fs"]); v = m.value(b["state"], Sl, Su, b["taus"], r); v.pop("disc")
        rows.append(dict(Scenario=name, **v, Sl_star=m.balanced_lower_bound(b["state"], Su, b["taus"], r)))
    return pd.DataFrame(rows).set_index("Scenario")
