"""Section 3.1: construction of the daily NSW1 price series from AEMO files."""
import glob, zipfile, io
import numpy as np, pandas as pd
from scipy import stats
from . import config as C


def _read_files():
    """Read all PRICE_AND_DEMAND_*_NSW1.csv files from DATA_DIR (loose CSVs or zip archives)."""
    frames = []
    for f in sorted(glob.glob(str(C.DATA_DIR / "*.csv"))):
        frames.append(pd.read_csv(f))
    for z in sorted(glob.glob(str(C.DATA_DIR / "*.zip"))):
        with zipfile.ZipFile(z) as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".csv"):
                    frames.append(pd.read_csv(io.BytesIO(zf.read(name))))
    if not frames:
        raise FileNotFoundError(f"No AEMO CSV or zip files found in {C.DATA_DIR}")
    return pd.concat(frames, ignore_index=True)


def load_daily_prices():
    """Daily average regional reference price (RRP), AUD/MWh.

    AEMO timestamps mark the END of each interval, so the interval ending at 00:00
    belongs to the previous trading day: subtract one minute before taking the date.
    Averaging within the day also removes the effect of the October 2021 switch
    from 30-minute to 5-minute settlement.
    """
    df = _read_files()
    df = df[df["REGION"] == "NSW1"].copy()
    df["ts"] = pd.to_datetime(df["SETTLEMENTDATE"], format="%Y/%m/%d %H:%M:%S")
    df = df.drop_duplicates("ts").sort_values("ts")
    df["day"] = (df["ts"] - pd.Timedelta(minutes=1)).dt.normalize()
    daily = df.groupby("day")["RRP"].mean().rename("P")
    daily.index.name = "date"
    return daily


def split(daily):
    return daily[:C.ESTIMATION_END], daily[C.EVALUATION_START:]


def describe(x):
    """Table 1 statistics."""
    x = np.asarray(x, float)
    return {"Observations": len(x), "Mean": x.mean(), "Median": np.median(x),
            "Standard deviation": x.std(ddof=1), "Minimum": x.min(), "Maximum": x.max(),
            "Skewness": stats.skew(x), "Excess kurtosis": stats.kurtosis(x),
            "10th percentile": np.quantile(x, 0.10), "95th percentile": np.quantile(x, 0.95)}
