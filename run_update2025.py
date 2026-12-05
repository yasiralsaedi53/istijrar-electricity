"""Extension to December 2025 (Section 4.6, Table 7, Figure 7). Needs data/hourly/NEM_MASTER_HOURLY_2022_2025.csv.
Usage: python run_update2025.py [check|windows|eval|fig]"""
import sys, json, time
import numpy as np, pandas as pd
from istijrar import config as C
from istijrar import update2025 as U, extensions as E
pd.set_option("display.width", 220); pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
OUT = C.RESULTS_DIR; OUT.mkdir(exist_ok=True)
part = sys.argv[1] if len(sys.argv) > 1 else "check"
daily = U.load_extended_daily()
WINDOWS = [("2018-2021 (baseline)", "2018-01-01", "2021-12-31", "2022-01-01", C.R_ANNUAL),
           ("Jul 2019 - Jun 2023", U.PRE2_START, U.PRE2_END, U.EVAL2_START, U.R_JUL2023),
           ("2022-2025", U.RECENT_START, U.RECENT_END, "2026-01-01", U.R_DEC2025),
           ("Jul 2023 - Dec 2025", U.POST_START, U.RECENT_END, "2026-01-01", U.R_DEC2025)]

if part == "check":
    oc = U.overlap_check(); print(oc); print("missing days:", int(daily.isna().sum()), len(daily))
    t = pd.Series(U.describe(daily[U.EVAL2_START:U.EVAL2_END])); print(t); t.to_csv(OUT / "table7_descriptive_2023_2025.csv")
    json.dump(oc, open(OUT / "overlap_check.json", "w"), default=float, indent=1)

if part == "windows":    # Table 7, Panel A
    for neutral in (False, True):
        rows = {name: U.window_results(daily, s, e, c0, r, neutral=neutral) for name, s, e, c0, r in WINDOWS}
        df = pd.DataFrame(rows); print("neutral" if neutral else "filtered"); print(df)
        df.to_csv(OUT / f"table7_windows_{'neutral' if neutral else 'filtered'}.csv")

if part == "eval":       # Table 7, Panel B
    pre = daily[U.PRE2_START:U.PRE2_END]; Sl, Su = pre.quantile(C.LOWER_PCT), pre.quantile(C.UPPER_PCT)
    acc = {}
    for name, rec in [("Fixed parameters", False), ("Recalibrated quarterly", True)]:
        bt = U.second_evaluation(daily, Sl, Su, recalibrate=rec)
        bt.to_csv(OUT / f"table7_eval_{'recal' if rec else 'fixed'}.csv", index=False)
        a = U.accuracy(bt); ci = E.block_bootstrap_ci(bt.assign(gbm_V=bt["nojump_V"]))
        a.update(cov_lo=ci.loc["Coverage", "CI low"], cov_hi=ci.loc["Coverage", "CI high"],
                 DM_p_nojump=E.diebold_mariano(bt, "nojump_V")["p_value"]); acc[name] = a; print(name, a)
    df = pd.DataFrame(acc).T; df["Sl"], df["Su"] = Sl, Su; print(df); df.to_csv(OUT / "table7_eval_accuracy.csv")

if part == "fig":        # Figure 7
    from istijrar import figures
    pre = daily[U.PRE2_START:U.PRE2_END]
    figures.fig7_second_evaluation(pd.read_csv(OUT / "table7_eval_fixed.csv"), pre.quantile(C.UPPER_PCT), pre.quantile(C.LOWER_PCT))
