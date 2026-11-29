# %% [markdown]
# # Integrated Retail Analytics for Store Optimization and Demand Forecasting
#
# **Goal:** use 2.7 years of weekly sales from 45 retail stores (81 departments each) to
# 1. find and handle unusual sales weeks (anomaly detection),
# 2. understand trends, seasonality and holiday effects (time-series analysis),
# 3. group similar stores and departments (segmentation) and check the groups are good,
# 4. infer which departments sell together (market-basket style association rules),
# 5. forecast weekly sales per store-department, short term and long term,
# 6. measure how CPI, unemployment, fuel price and temperature move sales,
# 7. turn all of it into marketing, inventory and store strategies.
#
# **Data (3 files):**
# | file | grain | columns |
# |---|---|---|
# | `sales.csv` | store × dept × week | Weekly_Sales, IsHoliday |
# | `features.csv` | store × week | Temperature, Fuel_Price, MarkDown1-5, CPI, Unemployment, IsHoliday |
# | `stores.csv` | store | Type (A/B/C), Size (sq ft) |
#
# Helper functions (loader, calendar features, anomaly detector, metrics) are in `src/retail_utils.py`.

# %% [markdown]
# | | |
# |---|---|
# | **Project type** | Unsupervised + regression + time series (with EDA) |
# | **Contribution** | Individual |
# | **Team member** | Pranati Pradhan |
# | **GitHub** | https://github.com/pranatipradhanwork-alt/retail-analytics-demand-forecasting |
# | **Live dashboard** | https://retail-analytics-demand-forecasting.streamlit.app/ |
#
# ## Business context
#
# A retail chain makes thousands of small decisions every week: how much stock each department in each store should order, which stores get promotions, and how much extra to prepare for the holidays. If a store orders too much, cash is tied up in stock that later has to be marked down. If it orders too little, shelves go empty and customers buy elsewhere. Both mistakes cost the most in the few holiday weeks that carry a big share of the year's sales.
#
# Two things make these decisions hard. First, sales are strongly **seasonal**, so a simple average is misleading. Second, **stores are not alike**: one rule for every store wastes money. Unemployment, temperature, fuel prices and inflation shift demand too, and without customer receipts the business can't directly see which products are bought together.
#
# ## Problem statement
#
# Using weekly sales for 45 stores × 81 departments (421,570 rows), plus store type and size and weekly temperature, fuel price, CPI, unemployment, markdowns and holiday flags:
# 1. detect unusual sales weeks and decide which are errors and which are real demand,
# 2. analyse trends, seasonality and holiday effects,
# 3. segment stores and departments, and evaluate segment quality,
# 4. infer departments that sell together without transaction data,
# 5. forecast weekly sales per store-department, short and long term,
# 6. measure the impact of external factors,
# 7. turn the findings into inventory, marketing and store strategies.
#
# **Success criteria:** forecasts are scored on unseen weeks with WMAE (holiday weeks ×5) and WAPE, and must beat naive baselines. Segments must be well separated, stable and actionable. Nothing from the test period may leak into training.
#
# ## Project summary
#
# The robust anomaly detector reaches **F1 0.94** on planted anomalies (normal z-score 0.72), and shows that most anomalies are holiday demand. Sales are highly seasonal (STL strength **0.99**): the pre-Christmas week is **+51%** and Thanksgiving **+43%**. KMeans finds **5 store segments** (silhouette 0.24, separation ratio 2.0, bootstrap ARI 0.66) and 4 department seasonal groups. FP-Growth finds **149 department rules** (lift up to 3.7). The 1-week gradient boosting forecast has **8.1% WAPE**, and the 26-week chain forecast is within **2.0% MAPE**. Temperature (peak ≈ 74°F) and unemployment (−2.8% per point) significantly affect sales. Markdowns pay off in promotion-driven stores (+4.0 pp) but hardly at all in steady stores (+0.8 pp).

# %%
import sys
import json
import warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from retail_utils import (HOLIDAYS, MARKDOWN_COLS, load_raw, add_calendar_features,
                          regression_report, robust_anomaly_scores, naive_zscores, savefig)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.figsize": (11, 4), "axes.titleweight": "bold"})
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
SEED = 42
RESULTS: dict = {}  # key numbers collected for the report

# %% [markdown]
# ## 1. Data Understanding

# %%
sales, features, stores = load_raw()
for name, d in [("sales", sales), ("features", features), ("stores", stores)]:
    print(f"{name:9s} shape={d.shape}  dates: "
          + (f"{d.Date.min().date()} → {d.Date.max().date()}" if "Date" in d else "-"))
display(sales.head(3), features.head(3), stores.head(3))

# %%
print("Stores:", sales.Store.nunique(), "| Departments:", sales.Dept.nunique(),
      "| Store-dept series:", sales.groupby(["Store", "Dept"]).ngroups)
print("Negative weekly sales rows (returns > sales):", (sales.Weekly_Sales < 0).sum())
display(sales.Weekly_Sales.describe().to_frame().T)

missing = features.isna().mean().mul(100).round(1).rename("% missing").to_frame()
missing["first non-missing date"] = [features.loc[features[c].notna(), "Date"].min().date()
                                     if features[c].notna().any() else None for c in features.columns]
display(missing[missing["% missing"] > 0])
RESULTS["n_rows"] = len(sales)
RESULTS["n_negative"] = int((sales.Weekly_Sales < 0).sum())

# %% [markdown]
# **What the missing values tell us:** MarkDown1-5 do not start until **Nov 2011** - before that the
# retailer simply did not record promotions, so "missing" means "no markdown data", not random loss.
# CPI and Unemployment are missing only for **May-Jul 2013**, which is *after* the last sales week
# (26 Oct 2012), so they never touch the modelling rows. We still forward-fill them per store.

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.histplot(np.log1p(sales.Weekly_Sales.clip(lower=0)), bins=60, ax=axes[0])
axes[0].set(title="Weekly sales (log1p) - heavy right tail", xlabel="log1p(Weekly_Sales)")
sw_type = sales.merge(stores, on="Store")
sns.boxplot(data=sw_type, x="Type", y="Weekly_Sales", showfliers=False, ax=axes[1], order=list("ABC"))
axes[1].set(title="Dept weekly sales by store type (no outliers)")
avg_store = sales.groupby("Store").Weekly_Sales.sum().div(sales.Date.nunique()).rename("AvgWeeklySales")
s_info = stores.set_index("Store").join(avg_store)
sns.scatterplot(data=s_info, x="Size", y="AvgWeeklySales", hue="Type", hue_order=list("ABC"), s=70, ax=axes[2])
axes[2].set(title="Bigger stores sell more")
plt.tight_layout(); savefig(fig, "01_distributions"); plt.show()
print("Corr(Size, avg weekly store sales) =", round(s_info.Size.corr(s_info.AvgWeeklySales), 3))
display(s_info.groupby("Type").agg(stores=("Size", "size"), avg_size=("Size", "mean"),
                                   avg_weekly_sales=("AvgWeeklySales", "mean")))

# %%
dept_share = sales.groupby("Dept").Weekly_Sales.sum().sort_values(ascending=False)
dept_share = dept_share / dept_share.sum()
print(f"Top 10 of 81 departments = {dept_share.head(10).sum():.1%} of all sales")
print(f"Top 20 departments      = {dept_share.head(20).sum():.1%} of all sales")
fig, ax = plt.subplots(figsize=(11, 3.5))
dept_share.head(25).mul(100).plot.bar(ax=ax, color="#4C72B0")
ax.set(title="Share of total sales - top 25 departments", ylabel="% of sales", xlabel="Dept")
savefig(fig, "02_dept_share"); plt.show()
RESULTS["top10_dept_share"] = float(dept_share.head(10).sum())

# %% [markdown]
# **Key takeaways - data understanding**
# * 421,570 rows = 45 stores × 81 departments × 143 weeks (Feb 2010 - Oct 2012); 3,331 store-dept series.
# * **Size is the single biggest driver of store sales** (correlation 0.85). Type A stores average $1.38M/week, B $0.82M, C $0.47M.
# * Sales are concentrated: the **top 10 departments make 46% of revenue**, the top 20 make 68%.
# * 1,285 weeks have negative sales (returns larger than sales) - small, but they must not be treated as demand.

# %% [markdown]
# ## 2. Data Preprocessing and Feature Engineering
#
# Steps:
# 1. **Markdowns:** missing → 0, plus `HasMarkDown` and `MarkDownPeriod` flags so a model can tell
#    "no promotion" apart from "promotion not recorded yet". Negative markdown values (data errors) → 0.
# 2. **CPI / Unemployment:** forward-fill within each store (only 2013 rows are missing).
# 3. **Negative sales:** kept in the raw column for honest evaluation, flagged, and set to 0 in the
#    cleaned target.
# 4. **New features:** named holiday flags, `IsPreChristmas` (the real peak is the week *before* the
#    flagged Christmas week), weeks to Christmas, store type code, size band, total markdown,
#    markdown as % of store sales, and last-year sales for the same week (`Sales_Lag52`).

# %%
feat = features.sort_values(["Store", "Date"]).copy()
feat[["CPI", "Unemployment"]] = feat.groupby("Store")[["CPI", "Unemployment"]].ffill()
neg_md = int((feat[MARKDOWN_COLS] < 0).sum().sum())
feat["HasMarkDown"] = feat[MARKDOWN_COLS].notna().any(axis=1).astype(int)
feat[MARKDOWN_COLS] = feat[MARKDOWN_COLS].fillna(0).clip(lower=0)
feat["TotalMarkDown"] = feat[MARKDOWN_COLS].sum(axis=1)
feat["MarkDownPeriod"] = (feat.Date >= "2011-11-11").astype(int)
print("Negative markdown values set to 0:", neg_md)
print("Remaining NaNs in features:", int(feat.isna().sum().sum()))

df = (sales.merge(feat.drop(columns="IsHoliday"), on=["Store", "Date"], how="left")
           .merge(stores, on="Store", how="left"))
assert len(df) == len(sales), "merge changed row count"
df["IsHoliday"] = df.IsHoliday.astype(int)
df = add_calendar_features(df)
df["TypeCode"] = df.Type.map({"A": 0, "B": 1, "C": 2})
df["SizeBand"] = pd.qcut(df.Size, 4, labels=["S", "M", "L", "XL"])
df["IsReturnWeek"] = (df.Weekly_Sales < 0).astype(int)

# Last-year sales for the same store-dept-week (exact 52-week offset, joined on date).
lag52 = df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
lag52["Date"] = lag52["Date"] + pd.Timedelta(weeks=52)
df = df.merge(lag52.rename(columns={"Weekly_Sales": "Sales_Lag52"}), on=["Store", "Dept", "Date"], how="left")

store_week_sales = df.groupby(["Store", "Date"]).Weekly_Sales.transform("sum")
df["MarkDownPctOfSales"] = df.TotalMarkDown / store_week_sales.clip(lower=1)
df = df.sort_values(["Store", "Dept", "Date"]).reset_index(drop=True)
print("Model frame:", df.shape)
display(df[["Store", "Dept", "Date", "Weekly_Sales", "Type", "Size", "IsPreChristmas",
            "WeeksToChristmas", "TotalMarkDown", "HasMarkDown", "Sales_Lag52"]].sample(5, random_state=SEED))

# %% [markdown]
# ## 3. Anomaly Detection in Sales Data
#
# **Method - robust local z-score per store-department series.**
# For each of the 3,331 series we compare every week with the *rolling median of the 7 weeks around it*
# (its local normal level), and scale the gap by the series' MAD (median absolute deviation):
#
# `robust_z = 0.6745 × (actual − rolling median) / MAD`
#
# Medians and MAD are not dragged around by the spikes we are hunting, unlike mean and standard
# deviation. A week is an **anomaly** when `|robust_z| > 3.5` (standard cut-off for MAD scores) **and**
# the gap is larger than $1,000 (so tiny departments swinging from $20 to $90 are not flagged).

# %%
Z_CUT, MIN_GAP = 3.5, 1000


def flag_anomalies(scored: pd.DataFrame) -> pd.Series:
    return (scored.robust_z.abs() > Z_CUT) & (scored.resid.abs() > MIN_GAP)


scored = robust_anomaly_scores(df[["Store", "Dept", "Date", "Weekly_Sales"]])
df = df.join(scored[["expected", "resid", "mad", "robust_z"]])
df["IsAnomaly"] = flag_anomalies(df)
df["AnomalyDir"] = np.where(df.IsAnomaly, np.where(df.resid > 0, "spike", "drop"), "normal")
rate = df.IsAnomaly.mean()
print(f"Anomalous store-dept weeks: {df.IsAnomaly.sum():,} of {len(df):,} ({rate:.2%})")
display(df.AnomalyDir.value_counts().to_frame("rows"))
RESULTS["anomaly_rate"] = float(rate)
RESULTS["n_anomalies"] = int(df.IsAnomaly.sum())

# %% [markdown]
# About **5% of store-dept weeks** are flagged (17,018 spikes, 4,186 drops). We check next how reliable the detector is and whether those flags are noise or real business events.

# %% [markdown]
# ### 3.1 How good is the detector? (synthetic injection test)
# There are no labelled anomalies, so we **plant** 3,000 fake ones in normal weeks (70% spikes of
# 2.5-4× the real value, 30% sudden drops to 10-25%), re-run the detector and measure precision,
# recall and F1. We compare with the classic mean/std z-score (`|z| > 3`) per series.

# %%
from sklearn.metrics import precision_recall_fscore_support

rng = np.random.default_rng(SEED)
base = df[["Store", "Dept", "Date", "Weekly_Sales"]].copy()
cand = df.index[(~df.IsAnomaly) & (df.Weekly_Sales > 3000) & (df.IsHoliday == 0)
                & df.Date.between("2010-03-15", "2012-09-15")]
inj = rng.choice(cand, 3000, replace=False)
is_spike = rng.random(len(inj)) < 0.7
mult = np.where(is_spike, rng.uniform(2.5, 4.0, len(inj)), rng.uniform(0.10, 0.25, len(inj)))
syn = base.copy()
syn.loc[inj, "Weekly_Sales"] = syn.loc[inj, "Weekly_Sales"] * mult

syn_scored = robust_anomaly_scores(syn).loc[syn.index]
truth = syn.index.isin(inj)
eval_mask = ~df.IsAnomaly.values  # ignore weeks that were already anomalous before injection
pred_robust = flag_anomalies(syn_scored).values
pred_naive = (naive_zscores(syn).abs() > 3).values

rows = []
for name, pred in [("Robust rolling-median MAD (ours)", pred_robust), ("Naive mean/std z-score", pred_naive)]:
    p, r, f, _ = precision_recall_fscore_support(truth[eval_mask], pred[eval_mask], average="binary")
    rows.append({"detector": name, "precision": p, "recall": r, "F1": f})
det_eval = pd.DataFrame(rows).set_index("detector")
display(det_eval)
for kind, m in [("spikes", is_spike), ("drops", ~is_spike)]:
    print(f"Recall on injected {kind}: robust={pred_robust[np.isin(syn.index, inj[m])].mean():.2%}  "
          f"naive={pred_naive[np.isin(syn.index, inj[m])].mean():.2%}")
RESULTS["detector_eval"] = det_eval.round(3).to_dict(orient="index")

# %% [markdown]
# **Result:** the robust detector finds **99.5% of planted anomalies with 90% precision (F1 = 0.94)** versus F1 = 0.72 for the naive z-score.
# The big difference is on **drops** (98% vs 38% recall): a mean/std z-score is inflated by the holiday peaks, so it cannot see a sudden fall in an ordinary week.

# %% [markdown]
# ### 3.2 Why do anomalies happen? (holidays, markdowns, store type)

# %%
def rate_by(col):
    return df.groupby(col).IsAnomaly.mean().mul(100).rename("% anomalous")

holiday_name = np.select([df.IsSuperBowl == 1, df.IsLaborDay == 1, df.IsThanksgiving == 1,
                          df.IsChristmas == 1, df.IsPreChristmas == 1],
                         ["Super Bowl", "Labor Day", "Thanksgiving", "Christmas (flagged wk)",
                          "Pre-Christmas wk"], "Normal week")
df["HolidayName"] = holiday_name
cause = pd.concat({"holiday week": rate_by("HolidayName"),
                   "markdown running": rate_by(df.HasMarkDown.map({0: "no", 1: "yes"})),
                   "store type": rate_by("Type")}).to_frame()
display(cause)
spike_share_holiday = df.loc[df.AnomalyDir == "spike", "HolidayName"].ne("Normal week").mean()
print(f"Share of spikes that fall in a holiday / pre-Christmas week: {spike_share_holiday:.1%} "
      f"(those weeks are only {df.HolidayName.ne('Normal week').mean():.1%} of all weeks)")
RESULTS["anomaly_rate_by_holiday"] = cause.loc["holiday week"]["% anomalous"].round(2).to_dict()
RESULTS["spike_share_holiday"] = float(spike_share_holiday)

fig, axes = plt.subplots(1, 2, figsize=(16, 4))
wk = df.groupby("Date").agg(spikes=("AnomalyDir", lambda s: (s == "spike").sum()),
                            drops=("AnomalyDir", lambda s: (s == "drop").sum()))
wk.plot(ax=axes[0], color=["#C44E52", "#4C72B0"])
for d in pd.to_datetime(sum(HOLIDAYS.values(), [])):
    if d <= df.Date.max():
        axes[0].axvline(d, color="grey", ls=":", lw=1)
axes[0].set(title="Anomalous store-dept weeks over time (dotted = holiday weeks)", ylabel="count")
by_month = df.groupby("Month").IsAnomaly.mean().mul(100)
by_month.plot.bar(ax=axes[1], color="#55A868")
axes[1].set(title="% anomalous weeks by month", ylabel="%")
plt.tight_layout(); savefig(fig, "03_anomalies_over_time"); plt.show()

# %%
# Example: the high-volume series with the most anomalies.
big = df.groupby(["Store", "Dept"]).agg(n=("IsAnomaly", "sum"), vol=("Weekly_Sales", "mean"))
ex_store, ex_dept = big[big.vol > 20000].n.idxmax()
ex = df[(df.Store == ex_store) & (df.Dept == ex_dept)]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(ex.Date, ex.Weekly_Sales, label="weekly sales", lw=1.3)
ax.plot(ex.Date, ex.expected, label="rolling median (expected)", lw=1, ls="--", color="grey")
pts = ex[ex.IsAnomaly]
ax.scatter(pts.Date, pts.Weekly_Sales, color="#C44E52", zorder=5, s=40, label="anomaly")
ax.set(title=f"Store {ex_store} · Dept {ex_dept}: detected anomalies", ylabel="$ per week")
ax.legend(); savefig(fig, "04_anomaly_example"); plt.show()

# %% [markdown]
# **Business interpretation:** anomalies are mostly **holiday-driven, not errors**.
# * 38% of department-weeks in the **pre-Christmas week** and 27% in **Thanksgiving week** are anomalous, against 3.5% in normal weeks.
# * 43% of all spikes fall in holiday weeks, which are only 10% of the calendar.
# * Weeks with markdowns running are slightly more anomalous (5.7% vs 4.7%) - promotions create bursts.
# * Type C stores are very stable (2% anomalous) - small stores with steady, everyday demand.

# %% [markdown]
# ### 3.3 Store-level anomalies with Isolation Forest
# A second, multivariate view: each **store-week** is described by its sales relative to the store's
# normal level, week-on-week change, markdown intensity and temperature deviation. Isolation Forest
# isolates the 2% most unusual store-weeks.

# %%
from sklearn.ensemble import IsolationForest

sw = (df.groupby(["Store", "Date"])
        .agg(Sales=("Weekly_Sales", "sum"), IsHoliday=("IsHoliday", "max"),
             TotalMarkDown=("TotalMarkDown", "first"), Temperature=("Temperature", "first"),
             Fuel_Price=("Fuel_Price", "first"), CPI=("CPI", "first"),
             Unemployment=("Unemployment", "first"), HolidayName=("HolidayName", "first"))
        .reset_index())
sw["SalesRatio"] = sw.Sales / sw.groupby("Store").Sales.transform("median")
sw["WoW"] = sw.groupby("Store").Sales.pct_change().fillna(0)
sw["MDRatio"] = sw.TotalMarkDown / sw.groupby("Store").Sales.transform("median")
sw["TempDev"] = sw.Temperature - sw.groupby("Store").Temperature.transform("mean")
iso_cols = ["SalesRatio", "WoW", "MDRatio", "TempDev"]
iso = IsolationForest(n_estimators=300, contamination=0.02, random_state=SEED)
sw["IsoAnomaly"] = iso.fit_predict(sw[iso_cols]) == -1
top_weeks = (sw[sw.IsoAnomaly].groupby(["Date", "HolidayName"]).size()
             .sort_values(ascending=False).head(8).rename("stores flagged").to_frame())
display(top_weeks)
iso_holiday_share = sw.loc[sw.IsoAnomaly, "HolidayName"].ne("Normal week").mean()
print(f"Isolation Forest flagged {sw.IsoAnomaly.sum()} store-weeks; "
      f"{iso_holiday_share:.0%} are holiday / pre-Christmas weeks.")
RESULTS["iso_flagged"] = int(sw.IsoAnomaly.sum())
RESULTS["iso_holiday_share"] = float(iso_holiday_share)

# %% [markdown]
# Isolation Forest agrees from a different angle: **80% of the most unusual store-weeks are Thanksgiving / Christmas weeks** (33 of 45 stores were flagged on Thanksgiving 2011).
# One normal week stands out: **3 Feb 2012** (15 stores) - the week before the Super Bowl, consistent with pre-event stocking up.

# %% [markdown]
# ### 3.4 Anomaly handling
# Anomalies are **not all errors**. Holiday spikes are real demand the business must plan for, so:
# * **Holiday and pre-Christmas spikes → kept** (they are signal).
# * **Other anomalies → capped** to the rolling median ± 3.5 robust standard deviations (winsorising);
#   these are one-off events (stock-outs, data glitches, local events) that would teach a forecaster
#   the wrong pattern.
# * **Negative sales → 0** in the cleaned target (returns exceeding sales in that week).
#
# The raw column is kept so every forecast is still scored against what really happened.

# %%
band = Z_CUT * df["mad"] / 0.6745
cap_mask = df.IsAnomaly & (df.HolidayName == "Normal week")
df["Weekly_Sales_clean"] = df.Weekly_Sales.where(~cap_mask,
                                                 df.Weekly_Sales.clip(df.expected - band, df.expected + band))
df["Weekly_Sales_clean"] = df.Weekly_Sales_clean.clip(lower=0)
changed = (df.Weekly_Sales_clean != df.Weekly_Sales)
print(f"Rows capped: {cap_mask.sum():,} | rows changed incl. negatives→0: {changed.sum():,} "
      f"({changed.mean():.2%}) | total sales volume change: "
      f"{(df.Weekly_Sales_clean.sum() / df.Weekly_Sales.sum() - 1):+.3%}")
print(f"Holiday anomalies kept as real demand: {(df.IsAnomaly & ~cap_mask).sum():,}")
RESULTS["n_capped"] = int(cap_mask.sum())
RESULTS["n_holiday_kept"] = int((df.IsAnomaly & ~cap_mask).sum())

# %% [markdown]
# **Effect of handling:** 13,159 ordinary-week anomalies were capped and 8,045 holiday anomalies kept; total sales volume changed by only −0.5%, so the cleaning removes noise without erasing demand.

# %% [markdown]
# ## 4. Time-Based Analysis: trend, seasonality, holidays

# %%
chain = df.groupby("Date").Weekly_Sales.sum() / 1e6
fig, ax = plt.subplots(figsize=(13, 4))
chain.plot(ax=ax, lw=1.5)
colors = {"SuperBowl": "#55A868", "LaborDay": "#8172B2", "Thanksgiving": "#DD8452", "Christmas": "#C44E52"}
for name, dates in HOLIDAYS.items():
    for i, d in enumerate(pd.to_datetime(dates)):
        if d <= chain.index.max():
            ax.axvline(d, color=colors[name], ls="--", lw=1, label=name if i == 0 else None)
ax.set(title="Total weekly sales, all 45 stores ($M)", ylabel="$M", xlabel="")
ax.legend(ncol=4); savefig(fig, "05_chain_sales"); plt.show()
top5 = chain.sort_values(ascending=False).head(5)
display(top5.rename("$M").to_frame())

# %%
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf

stl = STL(chain, period=52, robust=True).fit()
fig = stl.plot(); fig.set_size_inches(12, 7); fig.suptitle("STL decomposition of chain weekly sales", y=1.01)
savefig(fig, "06_stl"); plt.show()
var = np.var
seas_strength = max(0, 1 - var(stl.resid) / var(stl.seasonal + stl.resid))
trend_strength = max(0, 1 - var(stl.resid) / var(stl.trend + stl.resid))
print(f"Seasonal strength = {seas_strength:.2f}   Trend strength = {trend_strength:.2f}  (0 = none, 1 = very strong)")
print(f"Trend: {stl.trend.iloc[0]:.1f}M/week (Feb 2010) → {stl.trend.iloc[-1]:.1f}M/week (Oct 2012)")
adf_level = adfuller(chain, autolag="AIC")
adf_diff = adfuller(chain.diff(52).dropna(), autolag="AIC")
print(f"ADF p-value, level = {adf_level[1]:.4f}; after 52-week differencing = {adf_diff[1]:.4f}")
RESULTS.update(seasonal_strength=float(seas_strength), trend_strength=float(trend_strength),
               adf_p_level=float(adf_level[1]), adf_p_seasdiff=float(adf_diff[1]))

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 4))
woy = df.groupby(["Year", "WeekOfYear"]).Weekly_Sales.sum().div(1e6).unstack(0)
woy.plot(ax=axes[0], lw=1.5)
axes[0].set(title="Same weeks, different years: the pattern repeats", xlabel="ISO week", ylabel="$M")
plot_acf(chain, lags=60, ax=axes[1])
axes[1].set(title="Autocorrelation: spike at lag 52 = yearly seasonality")
plt.tight_layout(); savefig(fig, "07_week_of_year_acf"); plt.show()
print("Correlation of weekly sales with the same week last year:",
      round(chain.autocorr(52), 3))
RESULTS["acf52"] = float(chain.autocorr(52))

# %%
# Holiday lift = average sales in that week / average normal-week sales.
normal = df[df.HolidayName == "Normal week"].groupby(["Store", "Dept"]).Weekly_Sales.mean().rename("normal")
lift = (df[df.HolidayName != "Normal week"].groupby(["HolidayName", "Store", "Dept"]).Weekly_Sales.mean()
        .rename("hol").reset_index().merge(normal.reset_index(), on=["Store", "Dept"]))
chain_lift = lift.groupby("HolidayName")[["hol", "normal"]].sum().eval("hol / normal - 1").mul(100)
display(chain_lift.sort_values(ascending=False).rename("chain-wide lift %").to_frame())
dept_tg = (lift[lift.HolidayName == "Thanksgiving"].groupby("Dept")[["hol", "normal"]].sum()
           .query("normal > 2e5").eval("hol / normal - 1").mul(100).sort_values(ascending=False))
print("Departments with the biggest Thanksgiving lift (%):")
display(dept_tg.head(8).round(0).to_frame("lift %").T)
RESULTS["holiday_lift_pct"] = chain_lift.round(1).to_dict()
RESULTS["thanksgiving_top_depts"] = dept_tg.head(5).round(0).to_dict()

# %%
type_ts = df.groupby(["Date", "Type"]).Weekly_Sales.sum().unstack() / df.groupby("Type").Store.nunique()
yoy_type = {}
for t in "ABC":
    a = df[(df.Type == t) & df.Date.between("2011-02-04", "2011-10-28")].Weekly_Sales.sum()
    b = df[(df.Type == t) & df.Date.between("2012-02-03", "2012-10-26")].Weekly_Sales.sum()
    yoy_type[t] = 100 * (b / a - 1)
fig, ax = plt.subplots(figsize=(12, 3.8))
(type_ts / 1e3).rolling(4).mean().plot(ax=ax)
ax.set(title="Average sales per store by type (4-week rolling, $K)", ylabel="$K / store / week")
savefig(fig, "08_type_trend"); plt.show()
print("Year-on-year growth Feb-Oct 2012 vs 2011 by type (%):", {k: round(v, 2) for k, v in yoy_type.items()})
RESULTS["yoy_by_type"] = {k: round(v, 2) for k, v in yoy_type.items()}

# %% [markdown]
# **Key takeaways - time series**
# * **Seasonality is extremely strong (STL seasonal strength 0.99)**; sales correlate 0.93 with the same week last year. Trend is weak: ~$47M → $48.5M per week over 2.7 years.
# * The 5 biggest weeks are all Thanksgiving and the **week before Christmas** (up to $81M vs a ~$47M normal week).
# * **Pre-Christmas week lifts sales +51%, Thanksgiving +43%**, Super Bowl only +5%, Labor Day +2%.
#   The officially flagged "Christmas" week is actually **−6%** - it is the week *after* Christmas. That is why we built `IsPreChristmas`.
# * Thanksgiving lift is huge in a few departments (Dept 72 +437%, Dept 18 +388%, Dept 55 / 5 +289%) - these are the ones that need early stock.
# * Small Type C stores grew fastest year-on-year (+4.9% vs +2.1% for A).
# * ADF test rejects a unit root (p < 0.001): the series is stationary around its yearly pattern, so seasonal models and last-year lags are the right tools.

# %% [markdown]
# ## 5. Store Segmentation (+ Segmentation Quality Evaluation)
#
# Each store is described by **behaviour**, not just its official type:
# size, sales level, volatility (CV), holiday lift, Q4 share of annual sales, year-on-year growth,
# markdown intensity, and its regional context (average temperature, unemployment, CPI).
# We deliberately leave `Type` out of the inputs so we can check afterwards whether behaviour
# agrees with the official A/B/C label.

# %%
def store_profile(d: pd.DataFrame, s: pd.DataFrame) -> pd.DataFrame:
    g = s.groupby("Store")
    prof = pd.DataFrame({
        "AvgWeeklySales": g.Sales.mean(),
        "SalesCV": g.Sales.std() / g.Sales.mean(),
        "HolidayLift": s[s.IsHoliday == 1].groupby("Store").Sales.mean() / s[s.IsHoliday == 0].groupby("Store").Sales.mean(),
        "Q4Share": s[s.Date.dt.year.eq(2011) & s.Date.dt.month.isin([11, 12])].groupby("Store").Sales.sum()
                   / s[s.Date.dt.year.eq(2011)].groupby("Store").Sales.sum(),
        "YoYGrowth": s[s.Date.between("2012-02-03", "2012-10-26")].groupby("Store").Sales.sum()
                     / s[s.Date.between("2011-02-04", "2011-10-28")].groupby("Store").Sales.sum() - 1,
        "MarkDownIntensity": s[s.Date >= "2011-11-11"].groupby("Store").TotalMarkDown.mean()
                             / s[s.Date >= "2011-11-11"].groupby("Store").Sales.mean(),
        "Temperature": g.Temperature.mean(),
        "Unemployment": g.Unemployment.mean(),
        "CPI": g.CPI.mean(),
        "NumDepts": d.groupby("Store").Dept.nunique(),
    })
    return prof.join(stores.set_index("Store"))


prof = store_profile(df, sw)
seg_cols = ["Size", "AvgWeeklySales", "SalesCV", "HolidayLift", "Q4Share", "YoYGrowth",
            "MarkDownIntensity", "Temperature", "Unemployment", "CPI"]
X = prof[seg_cols].copy()
X["AvgWeeklySales"] = np.log(X.AvgWeeklySales)
display(prof[seg_cols].describe().T[["mean", "std", "min", "max"]])

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from sklearn.decomposition import PCA

Xs = StandardScaler().fit_transform(X)
k_rows = []
for k in range(2, 9):
    lab = KMeans(k, n_init=50, random_state=SEED).fit_predict(Xs)
    k_rows.append({"k": k, "silhouette": silhouette_score(Xs, lab),
                   "davies_bouldin": davies_bouldin_score(Xs, lab),
                   "calinski_harabasz": calinski_harabasz_score(Xs, lab)})
k_table = pd.DataFrame(k_rows).set_index("k")
display(k_table)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.3))
for ax, col, better in zip(axes, k_table.columns, ["higher", "lower", "higher"]):
    k_table[col].plot(marker="o", ax=ax); ax.set(title=f"{col} ({better} = better)")
plt.tight_layout(); savefig(fig, "09_choose_k"); plt.show()

# For actionability we pick the best silhouette among k = 3..6 (2 groups is too coarse for strategy).
K_STORE = int(k_table.loc[3:6, "silhouette"].idxmax())
km = KMeans(K_STORE, n_init=50, random_state=SEED).fit(Xs)
# Relabel clusters by average sales (0 = biggest sellers) so names stay stable.
order = pd.Series(km.labels_).groupby(km.labels_).apply(lambda i: prof.AvgWeeklySales.values[i.index].mean())
remap = {old: new for new, old in enumerate(order.sort_values(ascending=False).index)}
prof["Segment"] = pd.Series(km.labels_).map(remap).values
print("Chosen k =", K_STORE)
RESULTS["store_k_table"] = k_table.round(3).to_dict(orient="index")
RESULTS["K_STORE"] = K_STORE

# %%
# Quality checks: Ward agreement, bootstrap stability, per-cluster silhouette, separation.
ward = AgglomerativeClustering(K_STORE, linkage="ward").fit_predict(Xs)
ari_ward = adjusted_rand_score(prof.Segment, ward)
boot = []
rs = np.random.default_rng(SEED)
for _ in range(100):
    idx = rs.choice(len(Xs), int(0.8 * len(Xs)), replace=False)
    m = KMeans(K_STORE, n_init=20, random_state=int(rs.integers(1e6))).fit(Xs[idx])
    boot.append(adjusted_rand_score(prof.Segment, m.predict(Xs)))
sil_each = silhouette_samples(Xs, prof.Segment)
cent = np.vstack([Xs[prof.Segment == c].mean(0) for c in range(K_STORE)])
within = np.mean([np.linalg.norm(Xs[prof.Segment == c] - cent[c], axis=1).mean() for c in range(K_STORE)])
between = np.mean([np.linalg.norm(cent[i] - cent[j]) for i in range(K_STORE) for j in range(i + 1, K_STORE)])
quality = {
    "silhouette": silhouette_score(Xs, prof.Segment),
    "davies_bouldin": davies_bouldin_score(Xs, prof.Segment),
    "calinski_harabasz": calinski_harabasz_score(Xs, prof.Segment),
    "ARI KMeans vs Ward": ari_ward,
    "bootstrap ARI (mean)": float(np.mean(boot)),
    "bootstrap ARI (5th pct)": float(np.percentile(boot, 5)),
    "avg within-cluster distance": within,
    "avg between-centroid distance": between,
    "separation ratio (between / within)": between / within,
}
display(pd.Series(quality).round(3).to_frame("store segmentation quality"))
display(pd.Series(sil_each).groupby(prof.Segment.values).mean().round(3).rename("mean silhouette per segment").to_frame().T)
RESULTS["store_quality"] = {k: round(float(v), 3) for k, v in quality.items()}

# %%
pcs = PCA(2, random_state=SEED).fit(Xs)
P = pcs.transform(Xs)
fig, ax = plt.subplots(figsize=(8, 5.5))
sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=prof.Segment.values, style=prof.Type.values,
                palette="deep", s=110, ax=ax)
for i, st in enumerate(prof.index):
    ax.annotate(st, (P[i, 0], P[i, 1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set(title=f"Store segments in PCA space ({pcs.explained_variance_ratio_.sum():.0%} of variance)",
       xlabel="PC1", ylabel="PC2")
ax.legend(title="segment / type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig(fig, "10_store_segments_pca"); plt.show()

seg_profile = prof.groupby("Segment").agg(
    stores=("Size", "size"), avg_size=("Size", "mean"), avg_weekly_sales=("AvgWeeklySales", "mean"),
    sales_cv=("SalesCV", "mean"), holiday_lift=("HolidayLift", "mean"), q4_share=("Q4Share", "mean"),
    yoy_growth=("YoYGrowth", "mean"), markdown_intensity=("MarkDownIntensity", "mean"),
    temperature=("Temperature", "mean"), unemployment=("Unemployment", "mean"), cpi=("CPI", "mean"))
display(seg_profile)
display(pd.crosstab(prof.Segment, prof.Type, margins=True).rename_axis(index="Segment", columns="Type"))
print("Stores per segment:", prof.groupby("Segment").apply(lambda g: list(g.index)).to_dict())

# %%
# z-score heatmap: how each segment differs from the average store.
z = (prof.groupby("Segment")[seg_cols].mean() - prof[seg_cols].mean()) / prof[seg_cols].std()
fig, ax = plt.subplots(figsize=(12, 0.6 * K_STORE + 1.5))
sns.heatmap(z, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "z vs avg store"})
ax.set(title="Segment fingerprints (red = above average, blue = below)")
savefig(fig, "11_segment_heatmap"); plt.show()

# %% [markdown]
# **Segments found (k = 5) and what they mean**
#
# | seg | stores | profile | name |
# |---|---|---|---|
# | 0 | 13 (11 A) | largest stores, cooler regions, lower unemployment, average behaviour | **Flagship core stores** |
# | 1 | 4 (10, 12, 28, 34) | high unemployment (≈11%), low CPI, strong holiday lift | **Value-seeking, holiday-driven** |
# | 2 | 10 (7 A) | warm, high-CPI region, fastest growth | **Growing warm-region stores** |
# | 3 | 10 (all B) | mid-size, most volatile, biggest Q4 share and highest markdown intensity | **Promotion-driven seasonal stores** |
# | 4 | 8 (6 C + 2 small A) | smallest, steadiest, lowest holiday lift and markdowns | **Steady neighbourhood stores** |
#
# **Quality:** silhouette 0.24, separation ratio 2.0 (centroids are twice as far apart as stores are from their own centroid), Ward hierarchical clustering agrees (ARI 0.62), and the segments are fairly stable under 80% resampling (mean ARI 0.66).
# k = 2 has a higher silhouette (0.40) but only splits "small C stores vs everyone else", which is too coarse to act on. The silhouette is moderate because store behaviour is a continuum - the segments are useful planning groups, not hard natural clusters.
# Behaviour mostly matches the official type but adds insight: Type B splits into a **promotion-driven** group (seg 3) and stores that behave like A, and two small Type A stores (33, 36) behave like C stores.

# %% [markdown]
# ### 5.1 Department segmentation by seasonal shape
# Departments are clustered on their **52-week seasonal profile** (average sales per ISO week divided by
# the department's yearly average), so the groups mean "departments that peak at the same time".

# %%
dept_week = (df.groupby(["Dept", "Year", "WeekOfYear"]).Weekly_Sales_clean.sum().reset_index()
               .groupby(["Dept", "WeekOfYear"]).Weekly_Sales_clean.mean().unstack())
dept_week = dept_week.loc[:, 1:52]
coverage = df.groupby("Dept").Date.nunique()
dept_week = dept_week.loc[coverage[coverage >= 120].index].dropna()
dept_week = dept_week[dept_week.mean(axis=1) > 0]
shape = dept_week.div(dept_week.mean(axis=1), axis=0)
d_rows = []
for k in range(2, 9):
    lab = KMeans(k, n_init=50, random_state=SEED).fit_predict(shape)
    d_rows.append({"k": k, "silhouette": silhouette_score(shape, lab),
                   "davies_bouldin": davies_bouldin_score(shape, lab)})
dk = pd.DataFrame(d_rows).set_index("k"); display(dk)
K_DEPT = int(dk.loc[3:6, "silhouette"].idxmax())
dkm = KMeans(K_DEPT, n_init=50, random_state=SEED).fit(shape)
peak_week = pd.Series(dkm.cluster_centers_.argmax(1) + 1)
amp = pd.Series(dkm.cluster_centers_.max(1) / dkm.cluster_centers_.min(1))
dept_cluster = pd.Series(dkm.labels_, index=shape.index, name="DeptCluster")
print(f"Chosen k = {K_DEPT}  silhouette = {silhouette_score(shape, dkm.labels_):.3f}")
fig, ax = plt.subplots(figsize=(12, 4))
for c in range(K_DEPT):
    n = (dkm.labels_ == c).sum()
    ax.plot(range(1, 53), dkm.cluster_centers_[c], lw=2,
            label=f"cluster {c}: {n} depts, peak wk {peak_week[c]}, peak/trough {amp[c]:.1f}×")
ax.axhline(1, color="grey", lw=0.8)
ax.set(title="Department seasonal profiles (1.0 = department's average week)", xlabel="ISO week",
       ylabel="relative sales"); ax.legend(fontsize=8)
savefig(fig, "12_dept_clusters"); plt.show()
dept_sales = df.groupby("Dept").Weekly_Sales.sum()
dept_summary = pd.DataFrame({"depts": dept_cluster.value_counts().sort_index(),
                             "share_of_sales_%": dept_sales.groupby(dept_cluster).sum() / dept_sales.sum() * 100,
                             "peak_week": peak_week, "peak_to_trough": amp,
                             "examples": dept_cluster.groupby(dept_cluster).apply(lambda s: list(s.index[:8]))})
display(dept_summary)
RESULTS["K_DEPT"] = K_DEPT
RESULTS["dept_silhouette"] = float(silhouette_score(shape, dkm.labels_))
RESULTS["dept_summary"] = dept_summary.drop(columns="examples").round(2).to_dict(orient="index")
df = df.merge(dept_cluster.reset_index(), on="Dept", how="left")
df["DeptCluster"] = df.DeptCluster.fillna(-1).astype(int)   # -1 = sparse departments
df = df.merge(prof[["Segment"]].reset_index(), on="Store", how="left")

# %% [markdown]
# **Department clusters**
# * **Cluster 2 - steady core (53 depts, 78% of sales):** peak only 1.7× the trough → replenish on a regular schedule.
# * **Cluster 0 - holiday peakers (19 depts, 20% of sales, e.g. 5, 7, 72, 55, 14, 24):** 4.9× peak in week 51 → pre-build stock in Nov.
# * **Cluster 1 - extreme seasonal (Depts 18, 59):** 43× peak in December → almost all sales in a few weeks; buy once, clear fast.
# * **Cluster 3 - spring/summer seasonal (Depts 16, 56):** peak in week 21 (late May), 16× → garden/outdoor-style pattern.

# %% [markdown]
# ## 6. Market Basket Analysis (inferred from department sales)
#
# There are no till receipts, so we build **"baskets" from store-weeks**:
# * one transaction = one store in one week (6,435 transactions),
# * an item = a department that is **"hot"** that week - its share of the store's sales is at least 15%
#   above that department's usual share in that store.
#
# Using the *share* removes the "everything sells more when more shoppers come in" effect, so two
# departments that are hot together really gain demand together. We then mine frequent itemsets with
# **FP-Growth** and keep rules with high **lift** (lift > 1 = appear together more often than chance).

# %%
from mlxtend.frequent_patterns import fpgrowth, association_rules

pv = df.pivot_table(index=["Store", "Date"], columns="Dept", values="Weekly_Sales_clean", aggfunc="sum")
common = pv.columns[pv.notna().groupby(level="Store").any().sum() >= 40]  # depts in 40+ stores
pv = pv[common]
share = pv.div(pv.sum(axis=1), axis=0)
usual = share.groupby(level="Store").transform("median")
hot = (share > usual * 1.15) & pv.notna() & (pv > 500)
hot.columns = [f"D{c}" for c in hot.columns]
print(f"Transactions: {len(hot):,} | items (departments): {hot.shape[1]} | "
      f"avg hot depts per basket: {hot.sum(axis=1).mean():.1f}")
itemsets = fpgrowth(hot, min_support=0.10, use_colnames=True, max_len=3)
rules = association_rules(itemsets, metric="lift", min_threshold=1.0)
rules = rules[(rules.confidence >= 0.5) & (rules.lift >= 1.5)].sort_values("lift", ascending=False)
rules["rule"] = rules.antecedents.map(lambda s: " + ".join(sorted(s))) + "  →  " + rules.consequents.map(lambda s: " + ".join(sorted(s)))
print(f"Frequent itemsets: {len(itemsets):,} | strong rules (conf ≥ 0.5, lift ≥ 1.5): {len(rules):,}")
top_rules = rules[["rule", "support", "confidence", "lift"]].head(15)
display(top_rules)
RESULTS["n_rules"] = int(len(rules))
RESULTS["top_rules"] = top_rules.head(10).round(3).to_dict(orient="records")

# %%
# Pairwise lift heatmap for the 15 departments that appear most often in strong rules.
pair = rules[(rules.antecedents.map(len) == 1) & (rules.consequents.map(len) == 1)].copy()
pair["a"] = pair.antecedents.map(lambda s: next(iter(s)))
pair["b"] = pair.consequents.map(lambda s: next(iter(s)))
freq = pd.concat([pair.a, pair.b]).value_counts().head(15).index
p_all = hot.mean()
co = {(a, b): (hot[a] & hot[b]).mean() / (p_all[a] * p_all[b]) for a in freq for b in freq if a != b}
lift_mat = pd.Series(co).unstack().loc[freq, freq]
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(lift_mat, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "lift"})
ax.set(title="Which departments get hot together (lift)")
savefig(fig, "13_basket_lift"); plt.show()
# Which seasonal cluster do rule departments come from?
rule_depts = pd.Index(pd.concat([pair.a, pair.b]).str[1:].astype(int).unique())
print("Dept-cluster mix of departments in strong pair rules:",
      dept_cluster.reindex(rule_depts).value_counts().to_dict())

# %% [markdown]
# **Key takeaways - market basket**
# * 6,435 store-week baskets, 63 departments, 149 strong rules (confidence ≥ 0.5, lift ≥ 1.5).
# * **Group 1 - Depts 24, 31, 33 (+41):** when 31 and 33 are hot, 24 is hot 90% of the time (lift 3.7). These move together all year → place them next to each other and run joint promotions.
# * **Group 2 - Depts 5, 27, 55, 72 (+59):** a holiday-gift cluster (all in the holiday-peak department group). Example: 5 + 59 → 55 with 88% confidence, lift 3.3. Promote them as bundles in Nov-Dec.
# * **Cross-selling idea:** use the antecedent department as the "traffic driver" (put it on promotion) and place the consequent department next to it or on the same flyer, instead of discounting both.
# * **Limit:** these are *department-level co-movements across store-weeks*, not item-level baskets. With real receipts we would confirm them at product level.

# %% [markdown]
# ## 7. Demand Forecasting (weekly sales per store-department)
#
# **Validation:** two rolling-origin folds, each forecasting **26 weeks** that the model never saw:
# * Fold 1: train to 28 Oct 2011 → test 4 Nov 2011 - 27 Apr 2012 (includes Thanksgiving + Christmas)
# * Fold 2: train to 27 Apr 2012 → test 4 May - 26 Oct 2012 (includes Labor Day)
#
# **Metrics:** WMAE (holiday weeks weighted ×5, the original competition metric), MAE, RMSE, and
# WAPE (total absolute error ÷ total sales, a % that is easy to explain).
#
# **Models**
# | model | horizon | idea |
# |---|---|---|
# | Store-dept mean | long | average of training weeks |
# | Seasonal naive | long | same week last year |
# | **HGB long-term** | up to 26 wks | gradient boosting on calendar, holidays, store, externals, last-year sales, train-only encodings |
# | Last-week naive | 1 wk | last week's sales |
# | **HGB short-term** | 1 wk | long-term features + last 1, 2 weeks and 4-week average |
# | Holt-Winters | 26 wks | classic additive trend + 52-week seasonality on the chain total |
#
# Gradient boosting is trained on the **anomaly-cleaned** target with holiday weeks weighted ×5, and
# always scored against the **raw** sales.

# %%
from sklearn.ensemble import HistGradientBoostingRegressor

# Short-term lags (from the cleaned series, joined by exact date offset so gaps are respected).
for k in (1, 2, 3, 4):
    lag = df[["Store", "Dept", "Date", "Weekly_Sales_clean"]].copy()
    lag["Date"] = lag.Date + pd.Timedelta(weeks=k)
    df = df.merge(lag.rename(columns={"Weekly_Sales_clean": f"Lag{k}"}), on=["Store", "Dept", "Date"], how="left")
df["Roll4"] = df[["Lag1", "Lag2", "Lag3", "Lag4"]].mean(axis=1)
clean_l52 = df[["Store", "Dept", "Date", "Weekly_Sales_clean"]].copy()
clean_l52["Date"] = clean_l52.Date + pd.Timedelta(weeks=52)
df = df.merge(clean_l52.rename(columns={"Weekly_Sales_clean": "Lag52_clean"}), on=["Store", "Dept", "Date"], how="left")

EXTERNAL = ["Temperature", "Fuel_Price", "CPI", "Unemployment", "TotalMarkDown", "HasMarkDown"] + MARKDOWN_COLS
BASE = ["Store", "Dept", "Size", "TypeCode", "WeekOfYear", "Month", "IsHoliday", "IsSuperBowl",
        "IsLaborDay", "IsThanksgiving", "IsChristmas", "IsPreChristmas", "WeeksToChristmas",
        "Lag52_clean", "sd_mean", "sd_median", "sd_std", "dw_mean", "sw_ratio"]
LONG = BASE + EXTERNAL
SHORT = LONG + ["Lag1", "Lag2", "Roll4"]
FOLDS = {"Fold 1 (Nov11-Apr12)": ("2011-11-04", "2012-04-27"),
         "Fold 2 (May12-Oct12)": ("2012-05-04", "2012-10-26")}


def add_encodings(train: pd.DataFrame, frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Target encodings computed on the training window only (no leakage)."""
    sd = train.groupby(["Store", "Dept"])[target].agg(sd_mean="mean", sd_median="median", sd_std="std")
    # Department-by-week shape relative to the department's average (seasonal index).
    dw = (train.groupby(["Dept", "WeekOfYear"])[target].mean()
          / train.groupby("Dept")[target].mean()).rename("dw_mean")
    swr = (train.groupby(["Store", "WeekOfYear"])[target].mean()
           / train.groupby("Store")[target].mean()).rename("sw_ratio")
    out = frame.join(sd, on=["Store", "Dept"]).join(dw, on=["Dept", "WeekOfYear"]).join(swr, on=["Store", "WeekOfYear"])
    return out


def fit_hgb(train: pd.DataFrame, cols: list, target: str) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.08, max_iter=500, max_leaf_nodes=63,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=SEED,
        categorical_features=[c in ("Store", "Dept", "TypeCode") for c in cols])
    w = np.where(train.IsHoliday == 1, 5.0, 1.0)
    return model.fit(train[cols], train[target], sample_weight=w)


results, preds_store = [], {}
for fold, (start, end) in FOLDS.items():
    tr = df[df.Date < start]
    te = df[df.Date.between(start, end)]
    tr_e = add_encodings(tr, tr, "Weekly_Sales_clean")
    te_e = add_encodings(tr, te, "Weekly_Sales_clean")
    y = te_e.Weekly_Sales.values
    hol = te_e.IsHoliday.values
    fb = te_e.sd_median.fillna(0).values  # fallback for brand-new store-dept pairs
    cand = {
        "Store-dept mean": te_e.sd_mean.fillna(0).values,
        "Seasonal naive (last year)": np.where(te_e.Sales_Lag52.notna(), te_e.Sales_Lag52, fb),
        "Last-week naive (1-step)": np.where(te_e.Lag1.notna(), te_e.Lag1, fb),
    }
    m_long = fit_hgb(tr_e, LONG, "Weekly_Sales_clean")
    cand["HGB long-term (26 wk)"] = m_long.predict(te_e[LONG])
    m_short = fit_hgb(tr_e, SHORT, "Weekly_Sales_clean")
    cand["HGB short-term (1-step)"] = m_short.predict(te_e[SHORT])
    # Blend: average of the ML model and last year's (cleaned) sales - two different error sources.
    naive_clean = np.where(te_e.Lag52_clean.notna(), te_e.Lag52_clean, fb)
    cand["Blend: HGB long + seasonal naive"] = 0.5 * cand["HGB long-term (26 wk)"] + 0.5 * naive_clean
    if fold.startswith("Fold 2"):
        # Effect of anomaly handling: same model trained on the raw target.
        tr_raw = add_encodings(tr, tr, "Weekly_Sales")
        te_raw = add_encodings(tr, te, "Weekly_Sales")
        m_raw = fit_hgb(tr_raw.assign(Lag52_clean=tr_raw.Sales_Lag52), LONG, "Weekly_Sales")
        cand["HGB long-term, trained on RAW sales"] = m_raw.predict(te_raw.assign(Lag52_clean=te_raw.Sales_Lag52)[LONG])
        # Effect of external factors: same model without them.
        m_noext = fit_hgb(tr_e, BASE, "Weekly_Sales_clean")
        cand["HGB long-term, NO external factors"] = m_noext.predict(te_e[BASE])
        f2 = dict(model_long=m_long, te=te_e, tr=tr_e, preds=cand)
    for name, p in cand.items():
        results.append({"fold": fold, "model": name, **regression_report(y, p, hol)})
    print(f"{fold}: done ({len(tr):,} train rows, {len(te):,} test rows)")

res = pd.DataFrame(results)
res_tab = res.pivot_table(index="model", columns="fold", values=["WMAE", "WAPE_%"]).round(1)
res_tab[("WMAE", "mean")] = res_tab["WMAE"].mean(axis=1).round(1)
display(res_tab.sort_values(("WMAE", "mean")))
display(res[res.fold.str.startswith("Fold 2")].set_index("model").drop(columns="fold").round(1)
        .sort_values("WMAE"))
RESULTS["forecast"] = res.round(2).to_dict(orient="records")

# %%
te, P2 = f2["te"], f2["preds"]
agg = te.assign(**{k: v for k, v in P2.items()}).groupby("Date")[["Weekly_Sales", *P2.keys()]].sum() / 1e6

# Holt-Winters on the chain total (train window of fold 2 = 117 weeks > 2 seasons).
from statsmodels.tsa.holtwinters import ExponentialSmoothing

chain_tr = df[df.Date < "2012-05-04"].groupby("Date").Weekly_Sales.sum() / 1e6
chain_tr.index.freq = "W-FRI"
hw = ExponentialSmoothing(chain_tr, trend="add", seasonal="add", seasonal_periods=52,
                          initialization_method="estimated").fit()
agg["Holt-Winters (chain total)"] = hw.forecast(len(agg)).values
chain_mape = {m: float(np.mean(np.abs(agg[m] - agg.Weekly_Sales) / agg.Weekly_Sales) * 100)
              for m in ["Holt-Winters (chain total)", "Seasonal naive (last year)", "HGB long-term (26 wk)",
                        "Blend: HGB long + seasonal naive", "HGB short-term (1-step)"]}
display(pd.Series(chain_mape).round(2).rename("chain-total MAPE % (fold 2)").to_frame())
RESULTS["chain_mape_fold2"] = {k: round(v, 2) for k, v in chain_mape.items()}

fig, ax = plt.subplots(figsize=(12, 4))
agg.Weekly_Sales.plot(ax=ax, lw=2.5, color="black", label="actual")
for m, c in [("HGB long-term (26 wk)", "#C44E52"), ("HGB short-term (1-step)", "#55A868"),
             ("Seasonal naive (last year)", "#8172B2"), ("Holt-Winters (chain total)", "#DD8452")]:
    agg[m].plot(ax=ax, lw=1.4, label=m, color=c, ls="--" if "naive" in m or "Holt" in m else "-")
ax.set(title="Fold 2: chain total, actual vs forecast ($M)", ylabel="$M", xlabel="")
ax.legend(fontsize=8); savefig(fig, "14_forecast_chain"); plt.show()

# %%
# Where is the long-term model weakest? Error by store type, store segment and dept cluster.
te_err = te.assign(pred=P2["HGB long-term (26 wk)"])
te_err["abs_err"] = (te_err.Weekly_Sales - te_err.pred).abs()
breakdown = pd.concat({
    "store type": te_err.groupby("Type").apply(lambda g: g.abs_err.sum() / g.Weekly_Sales.abs().sum() * 100),
    "store segment": te_err.groupby("Segment").apply(lambda g: g.abs_err.sum() / g.Weekly_Sales.abs().sum() * 100),
    "dept cluster": te_err[te_err.DeptCluster >= 0].groupby("DeptCluster").apply(lambda g: g.abs_err.sum() / g.Weekly_Sales.abs().sum() * 100),
}).round(1).rename("WAPE %").to_frame()
display(breakdown)

ex_sd = te_err.groupby(["Store", "Dept"]).Weekly_Sales.mean().sort_values().index[-40]
e = te_err[(te_err.Store == ex_sd[0]) & (te_err.Dept == ex_sd[1])]
hist = df[(df.Store == ex_sd[0]) & (df.Dept == ex_sd[1]) & (df.Date >= "2011-05-01") & (df.Date < "2012-05-04")]
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(hist.Date, hist.Weekly_Sales, color="grey", label="history")
ax.plot(e.Date, e.Weekly_Sales, color="black", label="actual")
ax.plot(e.Date, e.pred, color="#C44E52", label="HGB long-term forecast")
ax.set(title=f"Store {ex_sd[0]} · Dept {ex_sd[1]}: 26-week forecast"); ax.legend()
savefig(fig, "15_forecast_example"); plt.show()

# %% [markdown]
# **Key takeaways - forecasting**
# * **Short-term (1-week) HGB is the best model:** WMAE $1,306 and WAPE 8.1% in fold 2; $1,933 / 10.7% in the holiday fold. It beats the last-week naive baseline by 17% (fold 2) and 52% (fold 1).
# * **Long-term (26 weeks):** HGB beats seasonal naive in fold 2 (9.7% vs 10.8% WAPE) but only ties it in the holiday fold. **Blending HGB with last year's sales** is the most reliable 26-week forecast: better than seasonal naive in both folds (fold 1 WMAE 2,000 vs 2,103; fold 2 1,529 vs 1,715).
# * At **chain level** the 26-week HGB is within **2.0% MAPE** of actual weekly totals, better than Holt-Winters (2.6%) and seasonal naive (2.5%).
# * Errors are largest for promotion-driven segment 3 (12.1% WAPE) and for very seasonal department clusters - exactly where safety stock is needed.
# * **Anomaly cleaning, honest result:** for this robust (absolute-error) boosting model, training on cleaned vs raw sales gives practically the same accuracy (raw is $16 better on a $1,550 WMAE, ~1%). The robust loss already ignores outliers, so cleaning matters more for simple methods and for the segmentation/profile features than for the boosted model.

# %% [markdown]
# ## 8. Impact of External Factors
# Three complementary views:
# 1. **Correlation** (pooled and *within-store*, i.e. after removing each store's average),
# 2. **Panel regression**: log(store weekly sales) on the external factors with store fixed effects,
#    week-of-year fixed effects (seasonality) and a linear trend; standard errors clustered by store,
# 3. **Model-based**: forecast accuracy with vs without external features (ablation) and permutation
#    importance in the gradient-boosting model.

# %%
ext = ["Temperature", "Fuel_Price", "CPI", "Unemployment", "TotalMarkDown"]
sw2 = sw.merge(prof[["Segment"]].reset_index(), on="Store")
sw2["WeekOfYear"] = sw2.Date.dt.isocalendar().week.astype(int)
pooled = sw2[["Sales", *ext]].corr()["Sales"].drop("Sales")
within_df = sw2[["Sales", *ext]] - sw2.groupby("Store")[["Sales", *ext]].transform("mean")
within = within_df.corr()["Sales"].drop("Sales")
corr_tab = pd.DataFrame({"pooled corr": pooled, "within-store corr": within}).round(3)
display(corr_tab)
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.heatmap(sw2[["Sales", *ext]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
ax.set(title="Store-week correlations"); savefig(fig, "16_external_corr"); plt.show()
RESULTS["external_corr"] = corr_tab.to_dict(orient="index")

# %%
import statsmodels.formula.api as smf

pan = sw2.copy()
pan["logSales"] = np.log(pan.Sales)
pan["t"] = (pan.Date - pan.Date.min()).dt.days / 365.25
pan["Temp10"] = pan.Temperature / 10
pan["Temp10_sq"] = pan.Temp10 ** 2
pan["logMD"] = np.log1p(pan.TotalMarkDown)
pan["Holiday"] = pan.IsHoliday.astype(int)
ols = smf.ols("logSales ~ Temp10 + Temp10_sq + Fuel_Price + CPI + Unemployment + logMD + t"
              " + C(Store) + C(WeekOfYear)", data=pan).fit(cov_type="cluster", cov_kwds={"groups": pan.Store})
# Holiday is not a separate term: every holiday falls in the same ISO week each year, so the
# week-of-year fixed effects already absorb it.
keep = ["Temp10", "Temp10_sq", "Fuel_Price", "CPI", "Unemployment", "logMD", "t"]
coef = pd.DataFrame({"coef": ols.params[keep], "p_value": ols.pvalues[keep],
                     "≈ % change in sales per +1 unit": (np.exp(ols.params[keep]) - 1) * 100}).round(4)
display(coef)
print(f"R² = {ols.rsquared:.3f} (most of it from store + week effects); n = {int(ols.nobs):,}")
RESULTS["panel_ols"] = coef.to_dict(orient="index")
RESULTS["panel_r2"] = float(ols.rsquared)

# %%
# Temperature bands: sales vs the store's own median.
sw2["SalesIdx"] = sw2.Sales / sw2.groupby("Store").Sales.transform("median")
sw2["TempBand"] = pd.cut(sw2.Temperature, [-10, 30, 45, 60, 75, 90, 110],
                         labels=["<30°F", "30-45", "45-60", "60-75", "75-90", ">90°F"])
nh = sw2[sw2.IsHoliday == 0]
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
sns.barplot(data=nh[nh.Date.dt.month.isin([1, 2, 3, 6, 7, 8, 9])], x="TempBand", y="SalesIdx", ax=axes[0],
            color="#4C72B0", errorbar=("ci", 95))
axes[0].axhline(1, color="grey", lw=0.8)
axes[0].set(title="Sales index by temperature (non-holiday, excl. Q4/Apr-May)", ylabel="sales ÷ store median")
unemp = prof.assign(SalesPerSqFt=prof.AvgWeeklySales / prof.Size)
sns.regplot(data=unemp, x="Unemployment", y="SalesPerSqFt", ax=axes[1], scatter_kws={"s": 50})
axes[1].set(title="Across stores: unemployment vs sales per sq ft")
plt.tight_layout(); savefig(fig, "17_temperature_unemployment"); plt.show()
print("Corr(store avg unemployment, sales per sq ft):", round(unemp.Unemployment.corr(unemp.SalesPerSqFt), 3))
RESULTS["corr_unemp_salespersqft"] = float(unemp.Unemployment.corr(unemp.SalesPerSqFt))

# %%
from sklearn.inspection import permutation_importance

samp = f2["te"].sample(40000, random_state=SEED)
pi = permutation_importance(f2["model_long"], samp[LONG], samp.Weekly_Sales, n_repeats=3,
                            random_state=SEED, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=LONG).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 6))
cols_ = ["#C44E52" if c in EXTERNAL else "#4C72B0" for c in imp.index]
imp.plot.barh(ax=ax, color=cols_); ax.invert_yaxis()
ax.set(title="Permutation importance, HGB long-term (red = external factor)", xlabel="MAE increase ($) when shuffled")
savefig(fig, "18_permutation_importance"); plt.show()
abl = res[res.fold.str.startswith("Fold 2")].set_index("model")
ext_gain = abl.loc["HGB long-term, NO external factors", "WMAE"] - abl.loc["HGB long-term (26 wk)", "WMAE"]
raw_gain = abl.loc["HGB long-term, trained on RAW sales", "WMAE"] - abl.loc["HGB long-term (26 wk)", "WMAE"]
print(f"Ablation (fold 2): removing external factors changes WMAE by {ext_gain:+.1f} $")
print(f"Anomaly cleaning (fold 2): training on raw sales changes WMAE by {raw_gain:+.1f} $")
RESULTS["perm_importance_top"] = imp.head(12).round(1).to_dict()
RESULTS["ext_ablation_wmae_delta"] = float(ext_gain)
RESULTS["raw_vs_clean_wmae_delta"] = float(raw_gain)

# %% [markdown]
# **Key takeaways - external factors**
# * **Temperature matters the most:** sales rise with temperature up to about **74°F** and then fall (positive linear + negative squared term, both p < 0.001).
# * **Unemployment hurts:** +1 percentage point of unemployment ≈ **−2.8% store sales** (p = 0.02) after controlling for store, season and trend.
# * **Fuel price, CPI and markdown spend have no significant effect** on total store sales once seasonality is removed (p = 0.50, 0.89, 0.29). CPI moves slowly and almost in a straight line, so its effect is absorbed by the trend.
# * Raw correlations are all weak (|r| ≤ 0.11 within stores) - external factors are **second-order drivers**; calendar and store history dominate.
# * In the model they still help: removing them makes the 26-week forecast **$48 WMAE worse (+3.1%)**. Permutation importance puts CPI, temperature and unemployment right after the history and calendar features.

# %% [markdown]
# ## 9. Personalization: markdown response by segment and inventory buffers
#
# **Markdown effectiveness.** Markdowns only exist from Nov 2011, so for each store-week in that period we
# compare sales with the **same week last year** (year-on-year growth, which removes seasonality) and
# split weeks into markdown quartiles *within each store*. If deep-markdown weeks grow faster than
# light-markdown weeks, markdowns are paying off in that segment.

# %%
sw_l = sw2[["Store", "Date", "Sales"]].copy()
sw_l["Date"] = sw_l.Date + pd.Timedelta(weeks=52)
md = sw2.merge(sw_l.rename(columns={"Sales": "Sales_LY"}), on=["Store", "Date"])
md = md[(md.Date >= "2011-11-11") & (md.TotalMarkDown > 0)].copy()
md["YoY"] = md.Sales / md.Sales_LY - 1
md["MDQuartile"] = md.groupby("Store").TotalMarkDown.transform(lambda s: pd.qcut(s, 4, labels=["Q1 light", "Q2", "Q3", "Q4 deep"]))
md_tab = md.groupby(["Segment", "MDQuartile"]).YoY.mean().mul(100).unstack()
md_tab["deep − light (pp)"] = md_tab["Q4 deep"] - md_tab["Q1 light"]
display(md_tab.round(2))
# Same idea per markdown type: correlation of each markdown (scaled by store size of sales) with YoY.
for c in MARKDOWN_COLS:
    md[c + "_pct"] = md.merge(feat[["Store", "Date", c]], on=["Store", "Date"])[c].values / md.Sales_LY
type_corr = md.groupby("Segment")[[c + "_pct" for c in MARKDOWN_COLS] + ["YoY"]].corr().xs("YoY", level=1)[
    [c + "_pct" for c in MARKDOWN_COLS]].round(3)
type_corr.columns = MARKDOWN_COLS
display(type_corr.rename_axis("corr with YoY growth"))
fig, ax = plt.subplots(figsize=(9, 3.5))
md_tab.drop(columns="deep − light (pp)").T.plot(marker="o", ax=ax)
ax.set(title="YoY sales growth by markdown depth, per store segment", ylabel="YoY growth %", xlabel="markdown quartile (within store)")
savefig(fig, "19_markdown_response"); plt.show()
RESULTS["markdown_response"] = md_tab.round(2).to_dict(orient="index")
RESULTS["markdown_type_corr"] = type_corr.to_dict(orient="index")

# %% [markdown]
# **Inventory buffers.** Safety stock covers forecast error: `safety stock = z × σ(error) × √lead time`.
# With a 95% service level (z = 1.65) and a 1-week lead time, σ is the standard deviation of the
# long-term model's weekly error in fold 2. We express it as weeks of average demand.

# %%
z_95, lead = 1.65, 1
inv = te_err.assign(err=te_err.Weekly_Sales - te_err.pred)
sd_stats = inv.groupby(["Store", "Dept", "Segment", "DeptCluster"]).agg(sigma=("err", "std"), mean_sales=("Weekly_Sales", "mean")).reset_index()
sd_stats = sd_stats[sd_stats.mean_sales > 500]
sd_stats["safety_stock"] = z_95 * sd_stats.sigma * np.sqrt(lead)
sd_stats["ss_weeks_of_demand"] = sd_stats.safety_stock / sd_stats.mean_sales
inv_tab = sd_stats.pivot_table(index="Segment", columns="DeptCluster", values="ss_weeks_of_demand", aggfunc="median").round(2)
display(inv_tab.rename_axis(index="store segment", columns="dept cluster (median weeks of demand)"))
RESULTS["safety_stock_weeks"] = {str(k): v for k, v in inv_tab.to_dict(orient="index").items()}

# %% [markdown]
# **Key takeaways - personalization**
# * Every segment grows more in deep-markdown weeks than in light ones, but by different amounts: **promotion-driven segment 3 gains +4.0 pp**, flagship and value segments ≈ +2.6 pp, and **steady neighbourhood segment 4 only +0.8 pp** → markdown money is wasted there.
# * **MarkDown2** is the type most linked with growth in segments 0-3 (r = 0.19-0.36); in segment 4 only MarkDown3 (0.17) and MarkDown1 (0.13) show a link. (Caveat: MarkDown2 is heavily used in holiday weeks, so part of this is timing.)
# * Safety stock for 95% service with a 1-week lead time: **≈0.16 weeks of demand for steady core departments, ≈0.25 for holiday peakers, 0.35-0.6 for spring seasonal and 0.55-1.15 for extreme seasonal** - highest in segments 1 and 3.
#
# ## 10. Strategy and Real-World Application
#
# **Inventory**
# 1. Run the **1-week HGB forecast** for weekly replenishment and the **blended 26-week forecast** for buying and staffing plans.
# 2. Set safety stock by **segment × department cluster** (table above) instead of one rule for all; steady core departments can run lean (≈0.16 weeks).
# 3. Pre-build stock for holiday-peak and extreme-seasonal departments by **early November**; the real peak is **Thanksgiving and the week before Christmas**, not the flagged Christmas week.
# 4. Watch the **anomaly detector weekly**: an unexpected drop in a normal week usually means a stock-out or a data problem - act on it within the week.
#
# **Marketing / markdowns**
# 1. Put markdown budget into **segment 3 (promotion-driven)** and holiday weeks; cut it in **segment 4 (steady neighbourhood)**, where deep markdowns add <1 pp of growth.
# 2. In **high-unemployment segment 1**, lead with value messaging and essentials; these stores also react strongly to holidays.
# 3. Use the association groups (24-31-33, 5-27-55-72-59) for **bundles, adjacency and shared flyers**: discount the traffic-driver department, not both.
# 4. In warm regions plan around temperature: demand softens above ~75°F, so move promotions to cooler weeks or indoor/seasonal categories.
#
# **Store optimization**
# 1. Benchmark stores **within their segment**, not just by type (e.g. stores 33 and 36 are Type A but behave like small C stores).
# 2. Growing warm-region stores (segment 2) are candidates for extra space and range expansion.
#
# **Real-world challenges**
# * **No receipt data**: basket rules are department-level proxies; confirm with POS data before changing layouts.
# * **Markdowns only from Nov 2011 and anonymised** (MarkDown1-5 not named), so their effect is hard to separate from holiday timing.
# * **Concept drift**: economy, competition and holiday dates move - retrain monthly and track WMAE per segment.
# * **Cold-start**: new stores or departments have no history; use the segment average until 8-12 weeks of data exist.
# * **Execution**: forecasts only help if they reach ordering systems and store teams - start with a pilot in one segment and measure the stock-out and markdown savings.

# %% [markdown]
# ## 11. Save results

# %%
out = ROOT / "reports"
prof.to_csv(out / "store_segments.csv")
dept_summary.to_csv(out / "dept_clusters.csv")
dept_cluster.to_csv(out / "dept_cluster_map.csv")
rules[["rule", "support", "confidence", "lift"]].head(50).to_csv(out / "association_rules_top50.csv", index=False)
res.to_csv(out / "forecast_results.csv", index=False)
(out / "results.json").write_text(json.dumps(RESULTS, indent=2, default=str))

# Compact files for the Streamlit dashboard (app/streamlit_app.py).
app_dir = out / "app_data"
app_dir.mkdir(exist_ok=True)
df[["Store", "Dept", "Date", "Weekly_Sales", "Weekly_Sales_clean", "expected", "robust_z",
    "AnomalyDir", "HolidayName", "Segment", "DeptCluster", "Type"]].round(2).to_csv(
    app_dir / "weekly.csv.gz", index=False)
fc = f2["te"][["Store", "Dept", "Date", "Weekly_Sales", "IsHoliday"]].copy()
for name in ["HGB short-term (1-step)", "HGB long-term (26 wk)", "Blend: HGB long + seasonal naive",
             "Seasonal naive (last year)"]:
    fc[name] = np.round(f2["preds"][name], 2)
fc.to_csv(app_dir / "forecast_fold2.csv.gz", index=False)
sw2.drop(columns=["HolidayName"]).round(4).to_csv(app_dir / "store_week.csv.gz", index=False)
md_tab.round(2).to_csv(app_dir / "markdown_response.csv")
inv_tab.to_csv(app_dir / "safety_stock_weeks.csv")
imp.round(2).rename("importance").to_csv(app_dir / "permutation_importance.csv")
k_table.to_csv(app_dir / "store_k_table.csv")
pd.DataFrame(P, columns=["PC1", "PC2"], index=prof.index).join(prof[["Segment", "Type"]]).to_csv(app_dir / "store_pca.csv")
pd.DataFrame(dkm.cluster_centers_, columns=range(1, 53)).to_csv(app_dir / "dept_cluster_profiles.csv")
print("Saved to", out)

# %% [markdown]
# ## 12. Conclusion
#
# The chain's sales are driven mainly by **store size and the yearly calendar**, especially Thanksgiving and the week *before* Christmas. Temperature and unemployment are smaller but real effects, while fuel price and CPI showed no significant effect once store and season were controlled.
#
# * **Anomaly detection:** a robust rolling-median detector (F1 0.94) showed that most unusual weeks are holiday demand, so those were kept and only ordinary-week outliers were capped.
# * **Time series:** seasonality is extremely strong (0.99), so last-year lags and holiday features are the most valuable inputs.
# * **Segmentation:** five behaviour-based store segments cut across the official A/B/C types and are stable under resampling. Four department groups separate steady departments from holiday and seasonal ones.
# * **Market basket:** two clear department groups move together (24-31-33 all year; 5-27-55-72-59 at the holidays), which gives bundling and layout ideas.
# * **Forecasting:** the 1-week model (8.1% WAPE) is best for replenishment, and the blend with last year's sales is the most reliable 26-week forecast (chain total within 2.0%).
# * **Strategy:** order with the forecasts, set safety stock by segment × department group, move markdown budget to promotion-driven stores and holiday weeks, bundle associated departments, and build holiday stock by early November.
#
# **Limitations and next steps:** department-level baskets instead of receipts, anonymised markdowns from Nov 2011 only, and two validation folds. Next steps are item-level transaction data, hierarchical and quantile forecasts, planned markdowns as forecast inputs, and monthly retraining with monitoring.
