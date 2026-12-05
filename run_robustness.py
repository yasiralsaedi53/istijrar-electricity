"""Robustness (Section 4.4 and Table 5). Usage: python run_robustness.py [quick|tail|rolling|bootstrap N]"""
import sys, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats
from istijrar import config as C
from istijrar.data import load_daily_prices, split
from istijrar.calibration import calibrate
from istijrar.analysis import baseline_setup
from istijrar import robustness as R, extensions as E
pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
OUT = C.RESULTS_DIR; OUT.mkdir(exist_ok=True)
daily = load_daily_prices(); est, test = split(daily)
cal = calibrate(est, hessian=False); b = baseline_setup(est, cal); p = cal["params"]
part = sys.argv[1] if len(sys.argv) > 1 else "quick"

if part == "quick":      # Table 5, Panels A-C; mixture test of Section 4.1
    mt = R.mixture_tests(est); print("mixture", mt); json.dump(mt, open(OUT / "mixture_test.json", "w"), default=float, indent=1)
    th = R.threshold_robustness(est, b); print(th); th.to_csv(OUT / "table5_thresholds.csv")
    rp = R.risk_premium(cal, b); print(rp); rp.to_csv(OUT / "table5_premium.csv")
    p1, st1, coef1 = R.single_factor_params(est, cal)
    sf = R.summary_values(p1, coef1, st1, b); print("single factor", sf)
    json.dump(dict(params=p1.__dict__, state=st1, values=sf), open(OUT / "table5_single_factor.json", "w"), default=float, indent=1)

if part == "tail":       # Section 4.4: generalized Pareto and empirical jump sizes
    x = E.jump_excesses(est); xi, _, beta = stats.genpareto.fit(x, floc=0.0)
    disc = np.exp(-C.R_ANNUAL * C.HORIZON / 365); rows = {}
    for name, smp in {"Generalized Pareto": lambda rng, k: stats.genpareto.rvs(xi, scale=beta, size=k, random_state=rng),
                      "Empirical jump sizes": lambda rng, k: rng.choice(x, k)}.items():
        m = E.SamplerModel(p, b["fs"], smp)
        P = np.vstack([m.simulate(b["state"], C.HORIZON, 150_000, seed=900 + s).astype(np.float32) for s in range(2)])
        rows[name] = E.mc_values_and_balance(P, b["Sl"], b["Su"], disc); print(name, rows[name]); del P
    df = pd.DataFrame(rows).T; df["xi"] = xi; print(df); df.to_csv(OUT / "tail_alternatives.csv")

if part == "rolling":    # Table 6, Panel B
    bt = R.rolling_backtest(daily, b["Sl"], b["Su"], window_years=4); bt.to_csv(OUT / "table6_rolling_4y.csv", index=False)
    acc = R.accuracy_rows(bt); print(acc); json.dump(acc, open(OUT / "table6_rolling_accuracy.json", "w"), default=float, indent=1)

if part == "bootstrap":  # Table 5, Panel D
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    t = time.time()
    with Pool(2) as pool:
        res = pool.map(R.bootstrap_one, [(est, cal, b, r) for r in range(B)], chunksize=1)
    df = pd.DataFrame(res); df.to_csv(OUT / "table5_bootstrap.csv", index=False); ok = df[df.ok]
    print(f"{len(ok)}/{B} ok in {(time.time()-t)/60:.1f} min")
    print(ok[["VC", "VF", "Delta", "Sl_star"]].describe(percentiles=[.025, .5, .975]))
    pct = [(est.values < v).mean() * 100 for v in ok["Sl_star"].quantile([.025, .5, .975])]
    print("Sl* percentiles", pct, " share Delta>0:", (ok.Delta > 0).mean(), " share Sl*>Sl:", (ok.Sl_star > b["Sl"]).mean())
