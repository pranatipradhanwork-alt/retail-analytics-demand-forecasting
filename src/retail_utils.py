"""Helper functions for the Integrated Retail Analytics project.

Everything that is reused across notebook sections lives here so the
notebook stays readable: data loading, calendar features, the anomaly
detector, evaluation metrics and a small plotting helper.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# The four holiday weeks flagged in the data (week-ending Friday dates).
# Source: dataset description. 2012 Thanksgiving/Christmas fall after the
# last sales week, so they only appear in features.csv.
HOLIDAYS = {
    "SuperBowl": ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "LaborDay": ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "Thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "Christmas": ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}
MARKDOWN_COLS = [f"MarkDown{i}" for i in range(1, 6)]


def savefig(fig: plt.Figure, name: str) -> None:
    """Save a figure to reports/figures at a consistent resolution."""
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three CSVs and parse dates (they are day-first: 05/02/2010)."""
    sales = pd.read_csv(DATA_DIR / "sales.csv")
    features = pd.read_csv(DATA_DIR / "features.csv")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    for df in (sales, features):
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    return sales, features, stores


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add year/month/week, named holiday flags and distance to Christmas."""
    df = df.copy()
    iso = df["Date"].dt.isocalendar()
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["WeekOfYear"] = iso.week.astype(int)
    df["Quarter"] = df["Date"].dt.quarter
    for name, dates in HOLIDAYS.items():
        df[f"Is{name}"] = df["Date"].isin(pd.to_datetime(dates)).astype(int)
    # Weeks until 25 Dec of the same year (negative after Christmas).
    xmas = pd.to_datetime(df["Year"].astype(str) + "-12-25")
    df["WeeksToChristmas"] = ((xmas - df["Date"]).dt.days // 7).astype(int)
    # The real Christmas shopping peak is the week *before* the flagged week.
    df["IsPreChristmas"] = df["WeeksToChristmas"].between(0, 1).astype(int)
    return df


def wmae(y_true, y_pred, is_holiday) -> float:
    """Weighted MAE used by the original Walmart competition: holiday weeks x5."""
    w = np.where(np.asarray(is_holiday).astype(bool), 5.0, 1.0)
    return float(np.sum(w * np.abs(np.asarray(y_true) - np.asarray(y_pred))) / np.sum(w))


def regression_report(y_true, y_pred, is_holiday) -> dict:
    """WMAE, MAE, RMSE and MAPE-on-total (robust to tiny departments)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return {
        "WMAE": wmae(y_true, y_pred, is_holiday),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        # WAPE = sum|err| / sum|actual| -> a scale-free % error.
        "WAPE_%": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y_true))),
    }


def robust_anomaly_scores(
    df: pd.DataFrame,
    value_col: str = "Weekly_Sales",
    group_cols: tuple = ("Store", "Dept"),
    window: int = 7,
) -> pd.DataFrame:
    """Robust z-score of each week against its own local trend.

    For every store-department series:
      expected  = centred rolling median over `window` weeks (local level)
      residual  = actual - expected
      robust_z  = 0.6745 * residual / MAD(residual)   (MAD = median |resid|)

    Rolling medians and MAD are not pulled around by the spikes we are
    trying to find, which is why this beats a plain mean/std z-score.
    Returns the frame with `expected`, `resid`, `mad`, `robust_z` columns.
    """
    df = df.sort_values([*group_cols, "Date"]).copy()
    g = df.groupby(list(group_cols))[value_col]
    df["expected"] = g.transform(
        lambda s: s.rolling(window, center=True, min_periods=3).median()
    )
    df["resid"] = df[value_col] - df["expected"]
    df["mad"] = df.groupby(list(group_cols))["resid"].transform(
        lambda r: np.median(np.abs(r.dropna())) if r.notna().any() else np.nan
    )
    # Guard against flat series (MAD = 0): fall back to 1% of the series level.
    floor = df.groupby(list(group_cols))[value_col].transform(lambda s: 0.01 * s.abs().median() + 1)
    df["mad"] = np.maximum(df["mad"].fillna(floor), floor)
    df["robust_z"] = 0.6745 * df["resid"] / df["mad"]
    return df


def naive_zscores(df: pd.DataFrame, value_col: str = "Weekly_Sales",
                  group_cols: tuple = ("Store", "Dept")) -> pd.Series:
    """Baseline detector: classic (mean, std) z-score per series."""
    g = df.groupby(list(group_cols))[value_col]
    return (df[value_col] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
