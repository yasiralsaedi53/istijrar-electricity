"""Section 5.2: cap that balances a given floor (curve of balanced bounds). Usage: python run_curve.py"""
import json
import numpy as np
from scipy.optimize import brentq
from istijrar import config as C
from istijrar.data import load_daily_prices, split
from istijrar.calibration import calibrate
from istijrar.analysis import baseline_setup
from istijrar.model import Model
est, _ = split(load_daily_prices()); cal = calibrate(est, hessian=False); b = baseline_setup(est, cal)
m = Model(cal["params"], b["fs"]); r = C.R_ANNUAL; st = b["state"]; taus = b["taus"]; out = {}
for Sl in [45.0, 50.0, 55.0]:
    VF = m.value(st, Sl, 1e4, taus, r)["VF"]
    Su = brentq(lambda u: m.value(st, 0.0, u, taus, r)["VC"] - VF, 80, 2000, xtol=1e-2)
    out[Sl] = dict(Su=Su, Su_pct=(est.values < Su).mean() * 100, VC=VF); print(Sl, out[Sl])
json.dump(out, open(C.RESULTS_DIR / "balanced_curve.json", "w"), indent=1, default=float)
