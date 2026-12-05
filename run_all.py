"""Reproduce the main tables and figures of the paper (Sections 4.1-4.5).

Usage:
    python run_all.py            # full run (about 15 minutes)
    python run_all.py --quick    # skip the out-of-sample evaluation and the figures

Outputs: results/*.csv, results/summary.json and figures/*.{png,tiff,eps}
"""
import sys, json, time
import numpy as np, pandas as pd
from istijrar import config as C
from istijrar.data import load_daily_prices, split, describe
from istijrar.calibration import calibrate
from istijrar.model import Model
from istijrar import analysis, backtest, figures, extensions as E

pd.set_option("display.width", 160); pd.set_option("display.float_format", lambda x: f"{x:,.4f}")


def section(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def main(quick=False):
    t0 = time.time(); C.RESULTS_DIR.mkdir(exist_ok=True); summary = {}

    section("Table 1. Descriptive statistics")
    daily = load_daily_prices(); est, test = split(daily)
    t1 = pd.DataFrame({"2018 - June 2023": describe(daily), "2018-2021": describe(est), "2022-2023": describe(test)})
    print(t1); t1.to_csv(C.RESULTS_DIR / "table1_descriptive.csv")

    section("Table 2. Calibrated parameters")
    cal = calibrate(est); p = cal["params"]; d = cal["diffusion"]; s = cal["spikes"]
    t2 = pd.DataFrame({"Estimate": [p.theta, p.kL, p.sL, p.kX, p.sX, p.lam, p.rho, p.w, p.eta1, p.eta2],
                       "Std. error": [d["se"]["theta"], d["se"]["kL"], d["se"]["sL"], d["se"]["kX"], d["se"]["sX"]] + [np.nan] * 5},
                      index=["theta", "kappa_L", "sigma_L", "kappa_X", "sigma_X", "lambda", "rho", "w", "eta_1", "eta_2"])
    print(t2); t2.to_csv(C.RESULTS_DIR / "table2_parameters.csv")
    print(f"half-lives: slow {np.log(2)/p.kL:.1f} days, fast {np.log(2)/p.kX:.2f} days; jumps {s['n_jumps']} "
          f"({p.lam*365.25:.1f}/yr); mixture LR (20) = {s['LR']:.2f}; mean jump = {p.mean_jump:.2f}; "
          f"long-run mean (21) = {p.long_run_mean():.2f} vs sample mean {est.mean():.2f}")
    summary["calibration"] = dict(params=p.__dict__, se=d["se"], n_jumps=s["n_jumps"], LR=s["LR"], mean_jump=p.mean_jump,
                                  long_run_mean=p.long_run_mean(), state_end=cal["state_end"], seasonal_coef=list(cal["coef"]))

    section("Goodness of fit (Figure 2)")
    fit, fit_sims = analysis.goodness_of_fit(est, cal); print(fit); fit.to_csv(C.RESULTS_DIR / "fit_statistics.csv")

    section("Table 3. Valuation and decomposition; balanced lower bound")
    b = analysis.baseline_setup(est, cal); val = analysis.valuation(est, cal, b)
    print(f"bounds: Sl = {b['Sl']:.2f}, Su = {b['Su']:.2f}; initial state = {tuple(round(float(x), 4) for x in b['state'])}")
    print(val["table"]); val["table"].to_csv(C.RESULTS_DIR / "table3_valuation.csv")
    print(f"balanced lower bound Sl* = {val['Sl_star']:.2f} ({val['Sl_star_percentile']:.1f}th percentile); GBM sigma = {val['sigma_gbm']:.4f}")
    summary["baseline"] = dict(Sl=b["Sl"], Su=b["Su"], Sl_star=val["Sl_star"], Sl_star_pct=val["Sl_star_percentile"],
                               sigma_gbm=val["sigma_gbm"], table=val["table"].to_dict())

    section("Verification: formulas vs 10^6 paths")
    ver, risk, act, jump_sims = analysis.verification_and_risk(cal, b, val)
    print(ver.to_string(index=False)); ver.to_csv(C.RESULTS_DIR / "verification.csv", index=False)

    section("Table 4. Settlement risk under conventional and balanced bounds (10^6 paths)")
    disc = np.exp(-C.R_ANNUAL * C.HORIZON / 365)
    t4 = pd.DataFrame(E.risk_profiles(Model(p, b["fs"]), b["state"],
                                      {"Unbounded": (None, None), "Conventional": (b["Sl"], b["Su"]),
                                       "Balanced": (val["Sl_star"], b["Su"])}, disc))
    print(t4); t4.to_csv(C.RESULTS_DIR / "table4_risk.csv")

    section("Matched GBM benchmarks and Corollary 2")
    gm = E.matched_gbm(est, cal, b, val["table"].loc["Calibrated model", "VA"], t4.loc["SD", "Unbounded"])
    print(gm); gm.to_csv(C.RESULTS_DIR / "gbm_matched.csv")
    sl = E.premium_slope(p, b["fs"], b["state"], b["Su"], b["taus"], C.R_ANNUAL, val["Sl_star"]); print(sl)
    summary["corollary2"] = sl

    section("Figure 5. Sensitivity")
    sens = analysis.sensitivity(cal, b); print(sens); sens.to_csv(C.RESULTS_DIR / "sensitivity.csv")

    if not quick:
        section("Table 6, Panel A. First out-of-sample evaluation (values at the payment date)")
        bt = backtest.run(daily, cal, b["Sl"], b["Su"], val["sigma_gbm"])
        acc = backtest.accuracy(bt); print(f"{len(bt)} weekly contracts"); print(acc)
        bt.to_csv(C.RESULTS_DIR / "table6_weekly.csv", index=False); acc.to_csv(C.RESULTS_DIR / "table6_accuracy.csv")
        dm = {k: E.diebold_mariano(bt, k) for k in ["nojump_V", "gbm_V"]}; print(dm)
        ci = E.block_bootstrap_ci(bt); print(ci); ci.to_csv(C.RESULTS_DIR / "table6_block_bootstrap.csv")
        summary["oos1"] = dict(dm=dm, mean_model_C=bt["model_C"].mean(), mean_real_C=bt["real_C"].mean())

        section("Figures 1-6")
        A = jump_sims["A"]; Ab = jump_sims["Ab"]
        Abal = np.concatenate([np.clip(Model(p, b["fs"]).simulate(b["state"], C.HORIZON, C.MC_PATHS, seed=C.SEED_MC_JUMPS + k),
                                       val["Sl_star"], b["Su"]).mean(1) for k in range(C.MC_BATCHES)])
        figures.fig1_prices(daily, b["Sl"], b["Su"]); figures.fig2_fit(est, cal, fit_sims)
        figures.fig3_balanced(cal, b, val); figures.fig4_settlement(A, Ab, Abal)
        figures.fig5_sensitivity(sens); figures.fig6_out_of_sample(bt, b["Su"])
        print(f"saved to {C.FIGURES_DIR}")

    json.dump(summary, open(C.RESULTS_DIR / "summary.json", "w"), indent=1, default=float)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} minutes.")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
