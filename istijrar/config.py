"""Settings used throughout the study. Changing a value here changes every result that depends on it."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # AEMO monthly CSV files (or a zip archive of them)
RESULTS_DIR = ROOT / "results"    # all tables (CSV/JSON) are written here
FIGURES_DIR = ROOT / "figures"    # all figures are written here

# Sample split (Section 3.1)
ESTIMATION_END = "2021-12-31"
EVALUATION_START = "2022-01-01"

# Calibration (Section 3.6)
JUMP_THRESHOLD = 3.0              # residual standard deviations
ACF_MAX_LAG = 120                 # days, for starting values of the Kalman estimation

# Baseline contract (Section 3.6)
CONTRACT_START = "2022-01-01"
HORIZON = 90                      # delivery days
LOWER_PCT, UPPER_PCT = 0.10, 0.95 # percentile rule for the bounds
R_ANNUAL = 0.001                  # 0.10% p.a. (RBA cash rate target, end-2021)

# Simulation
MC_BATCHES, MC_PATHS = 5, 200_000 # 10^6 paths for verification and risk measures
FIT_REPLICATIONS, FIT_BURN_IN = 300, 600
BACKTEST_STEP_DAYS = 7
BACKTEST_PATHS_WEEKLY, BACKTEST_PATHS_QUARTERLY = 4_000, 20_000
QUARTER_STARTS = ["2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01", "2023-01-01"]

# Random seeds (fixed for reproducibility)
SEED_FIT, SEED_MC_JUMPS, SEED_MC_NOJUMPS, SEED_BACKTEST = 5, 100, 300, 7

# Figure output formats. TIFF is written at 600 dpi with LZW compression; EPS is vector.
FIGURE_FORMATS = ["png", "tiff", "eps"]
