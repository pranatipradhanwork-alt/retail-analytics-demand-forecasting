"""Retail Analytics dashboard (Streamlit).

Reads the files the notebook saves in reports/ and reports/app_data/,
so the app needs no model training and starts in seconds.
Run locally:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
APP = REP / "app_data"

st.set_page_config(page_title="Retail Analytics", page_icon="📊", layout="wide")

SEGMENT_NAMES = {
    0: "Flagship core",
    1: "Value-seeking, holiday-driven",
    2: "Growing warm-region",
    3: "Promotion-driven seasonal",
    4: "Steady neighbourhood",
}
DEPT_CLUSTER_NAMES = {0: "Holiday peakers", 1: "Extreme seasonal (Dec)", 2: "Steady core",
                      3: "Spring/summer seasonal", -1: "Sparse departments"}
HOLIDAY_DATES = {
    "Super Bowl": ["2010-02-12", "2011-02-11", "2012-02-10"],
    "Labor Day": ["2010-09-10", "2011-09-09", "2012-09-07"],
    "Thanksgiving": ["2010-11-26", "2011-11-25"],
    "Christmas": ["2010-12-31", "2011-12-30"],
}


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    weekly = pd.read_csv(APP / "weekly.csv.gz", parse_dates=["Date"])
    fc = pd.read_csv(APP / "forecast_fold2.csv.gz", parse_dates=["Date"])
    sw = pd.read_csv(APP / "store_week.csv.gz", parse_dates=["Date"])
    seg = pd.read_csv(REP / "store_segments.csv")
    rules = pd.read_csv(REP / "association_rules_top50.csv")
    res = pd.read_csv(REP / "forecast_results.csv")
    results = json.loads((REP / "results.json").read_text())
    extra = {name: pd.read_csv(APP / f"{name}.csv", index_col=0) for name in
             ["markdown_response", "safety_stock_weeks", "permutation_importance", "store_k_table",
              "store_pca", "dept_cluster_profiles"]}
    return weekly, fc, sw, seg, rules, res, results, extra


weekly, fc, sw, seg, rules, res, R, X = load()
seg["SegmentName"] = seg.Segment.map(SEGMENT_NAMES)


def add_holiday_lines(fig, max_date=None):
    for name, dates in HOLIDAY_DATES.items():
        for d in dates:
            if max_date is None or pd.Timestamp(d) <= max_date:
                fig.add_vline(x=pd.Timestamp(d).timestamp() * 1000, line_dash="dot",
                              line_color=GOLD, opacity=0.7)
    return fig


# ---------------------------------------------------------------- theme (bold corporate)
NAVY, TEAL, RUST, GOLD, SLATE = "#1F3A5F", "#2F6F62", "#B5651D", "#E8B04B", "#5B6B7F"
TILE_COLORS = [NAVY, TEAL, RUST, SLATE, "#7A4E9C"]
PALETTE = [NAVY, TEAL, RUST, GOLD, SLATE, "#7A4E9C", "#9C3D54", "#4F8FBF"]

st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem; max-width: 1400px;}}
header[data-testid="stHeader"] {{background: transparent;}}
.topbar {{background: {NAVY}; color: #fff; border-radius: 10px; padding: 18px 24px; margin-bottom: 14px;
          display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;}}
.topbar h1 {{color: #fff; font-size: 1.7rem; margin: 0; padding: 0; font-weight: 700;}}
.topbar p {{color: #C9D6E8; margin: 4px 0 0; font-size: 0.9rem;}}
.pills span {{background: {GOLD}; color: {NAVY}; border-radius: 999px; padding: 4px 12px; margin-left: 6px;
             font-size: 0.8rem; font-weight: 600; white-space: nowrap;}}
.kpis {{display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; margin: 6px 0 18px;}}
.kpi {{border-radius: 10px; padding: 14px 16px; color: #fff;}}
.kpi .l {{font-size: 0.8rem; opacity: .85; margin: 0;}}
.kpi .v {{font-size: 1.9rem; font-weight: 700; margin: 2px 0 0; line-height: 1.2;}}
.kpi .s {{font-size: 0.75rem; opacity: .8; margin: 2px 0 0;}}
.sec {{color: {NAVY}; font-weight: 700; font-size: 1.25rem; border-left: 5px solid {GOLD};
       padding-left: 10px; margin: 8px 0 12px;}}
.stTabs [data-baseweb="tab-list"] {{gap: 4px; border-bottom: 2px solid #E9E2D6;}}
.stTabs [data-baseweb="tab"] {{background: #F1EBE0; border-radius: 8px 8px 0 0; padding: 8px 16px; color: {NAVY};}}
.stTabs [aria-selected="true"] {{background: {NAVY} !important; color: #fff !important;}}
.stTabs [aria-selected="true"] p {{color: #fff !important;}}
.stTabs [data-baseweb="tab-highlight"] {{background: {GOLD};}}
[data-testid="stPlotlyChart"] {{background: #fff; border: 1px solid #E9E2D6; border-radius: 10px; padding: 6px;}}
[data-testid="stDataFrame"] {{border: 1px solid #E9E2D6; border-radius: 10px;}}
</style>
""", unsafe_allow_html=True)

import plotly.io as pio
pio.templates["corporate"] = go.layout.Template(layout=dict(
    colorway=PALETTE, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    font=dict(color="#1F2937", size=13), title=dict(font=dict(color=NAVY, size=16)),
    xaxis=dict(gridcolor="#EFEAE0", linecolor="#D9D1C3"), yaxis=dict(gridcolor="#EFEAE0", linecolor="#D9D1C3"),
    legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(t=50, l=10, r=10, b=10)))
pio.templates.default = "plotly_white+corporate"
px.defaults.color_discrete_sequence = PALETTE


def kpi_row(items, where=st):
    """Solid coloured KPI tiles. items = [(label, value, sub), ...]"""
    tiles = "".join(
        f'<div class="kpi" style="background:{TILE_COLORS[i % len(TILE_COLORS)]}">'
        f'<p class="l">{label}</p><p class="v">{value}</p><p class="s">{sub}</p></div>'
        for i, (label, value, sub) in enumerate(items))
    where.markdown(f'<div class="kpis">{tiles}</div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- header
st.markdown("""
<div class="topbar">
  <div><h1>Integrated Retail Analytics</h1>
  <p>Store optimization and demand forecasting · weekly sales Feb 2010 – Oct 2012</p></div>
  <div class="pills"><span>45 stores</span><span>81 departments</span><span>421k rows</span></div>
</div>""", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Anomalies", "Seasonality", "Store segments", "Market basket",
                "Forecast", "External factors", "Strategy"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    det = R["detector_eval"]["Robust rolling-median MAD (ours)"]
    f2 = res[res.fold.str.startswith("Fold 2")].set_index("model")
    kpi_row([("Anomaly detector F1", f"{det['F1']:.2f}", "vs 0.72 naive z-score"),
             ("Seasonal strength", f"{R['seasonal_strength']:.2f}", "STL, scale 0–1"),
             ("Store segments", R["K_STORE"], f"silhouette {R['store_quality']['silhouette']:.2f}"),
             ("1-week forecast error", f"{f2.loc['HGB short-term (1-step)', 'WAPE_%']:.1f}%", "WAPE, unseen weeks"),
             ("26-week chain error", f"{R['chain_mape_fold2']['HGB long-term (26 wk)']:.1f}%", "MAPE, chain total")])

    chain = weekly.groupby("Date").Weekly_Sales.sum().div(1e6).reset_index()
    fig = px.line(chain, x="Date", y="Weekly_Sales", labels={"Weekly_Sales": "$M per week", "Date": ""},
                  title="Total weekly sales, all stores (dotted = holiday weeks)")
    st.plotly_chart(add_holiday_lines(fig), use_container_width=True)

    a, b = st.columns(2)
    by_type = seg.groupby("Type").agg(stores=("Store", "size"), avg_size=("Size", "mean"),
                                      avg_weekly_sales=("AvgWeeklySales", "mean")).reset_index()
    a.plotly_chart(px.scatter(seg, x="Size", y="AvgWeeklySales", color="Type", hover_name="Store",
                              title="Bigger stores sell more (corr 0.85)",
                              labels={"AvgWeeklySales": "avg weekly sales ($)"}),
                   use_container_width=True)
    dept = weekly.groupby("Dept").Weekly_Sales.sum().sort_values(ascending=False)
    share = (dept / dept.sum() * 100).head(20).reset_index()
    share["Dept"] = share.Dept.astype(str)
    b.plotly_chart(px.bar(share, x="Dept", y="Weekly_Sales", title="Top 20 departments, % of sales",
                          labels={"Weekly_Sales": "% of sales"}), use_container_width=True)

# ---------------------------------------------------------------- anomalies
with tabs[1]:
    section("Robust anomaly detection per store-department")
    st.markdown("Each week is compared with the **rolling median of the 7 weeks around it**, scaled by the "
                "series' MAD. A week is an anomaly when |robust z| > 3.5 and the gap is over $1,000. "
                "Holiday spikes are kept as real demand; other anomalies are capped.")
    ev = pd.DataFrame(R["detector_eval"]).T
    c = st.columns([1, 2])
    c[0].markdown("**Synthetic test (3,000 planted anomalies)**")
    c[0].dataframe(ev.style.format("{:.2f}"), use_container_width=True)
    rate = pd.Series(R["anomaly_rate_by_holiday"]).sort_values(ascending=False).reset_index()
    rate.columns = ["week", "% anomalous"]
    c[1].plotly_chart(px.bar(rate, x="week", y="% anomalous", title="Anomalies are mostly holiday demand"),
                      use_container_width=True)

    st.markdown("**Explore any series**")
    s1, s2 = st.columns(2)
    store = s1.selectbox("Store", sorted(weekly.Store.unique()), index=0, key="an_store")
    depts = sorted(weekly[weekly.Store == store].Dept.unique())
    dept_sel = s2.selectbox("Department", depts, index=depts.index(72) if 72 in depts else 0, key="an_dept")
    s = weekly[(weekly.Store == store) & (weekly.Dept == dept_sel)]
    fig = go.Figure()
    fig.add_scatter(x=s.Date, y=s.Weekly_Sales, name="weekly sales", mode="lines")
    fig.add_scatter(x=s.Date, y=s.expected, name="expected (rolling median)", mode="lines",
                    line=dict(dash="dash", color="grey"))
    for direction, color in [("spike", "#d62728"), ("drop", "#1f77b4")]:
        p = s[s.AnomalyDir == direction]
        fig.add_scatter(x=p.Date, y=p.Weekly_Sales, mode="markers", name=direction,
                        marker=dict(size=9, color=color), text=p.HolidayName)
    fig.update_layout(title=f"Store {store} · Dept {dept_sel}", yaxis_title="$ per week")
    st.plotly_chart(fig, use_container_width=True)
    n = s[s.AnomalyDir != "normal"]
    st.caption(f"{len(n)} anomalous weeks in this series · "
               f"{(n.HolidayName != 'Normal week').sum()} of them in holiday weeks (kept)")

# ---------------------------------------------------------------- seasonality
with tabs[2]:
    section("Trend, seasonality and holiday effects")
    kpi_row([("Seasonal strength (STL)", f"{R['seasonal_strength']:.2f}", "1 = fully seasonal"),
             ("Corr. with same week last year", f"{R['acf52']:.2f}", "lag-52 autocorrelation"),
             ("Trend strength", f"{R['trend_strength']:.2f}", "weak upward trend")])
    tmp = weekly.assign(Year=weekly.Date.dt.year, Week=weekly.Date.dt.isocalendar().week.astype(int))
    woy = tmp.groupby(["Year", "Week"]).Weekly_Sales.sum().div(1e6).reset_index()
    woy["Year"] = woy.Year.astype(str)
    st.plotly_chart(px.line(woy, x="Week", y="Weekly_Sales", color="Year",
                            title="Same weeks, different years: the pattern repeats",
                            labels={"Weekly_Sales": "$M", "Week": "ISO week"}), use_container_width=True)
    a, b = st.columns(2)
    lift = pd.Series(R["holiday_lift_pct"]).sort_values().reset_index()
    lift.columns = ["week", "lift %"]
    a.plotly_chart(px.bar(lift, x="lift %", y="week", orientation="h",
                          title="Holiday lift vs a normal week (flagged Christmas week is AFTER Christmas)"),
                   use_container_width=True)
    prof = X["dept_cluster_profiles"].T
    prof.index = prof.index.astype(int)
    prof.columns = [DEPT_CLUSTER_NAMES.get(int(c_), c_) for c_ in prof.columns]
    fig = px.line(prof, labels={"index": "ISO week", "value": "relative sales (1 = avg week)"},
                  title="Department seasonal clusters")
    b.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- segments
with tabs[3]:
    section("Store segmentation (KMeans, k = 5)")
    q = R["store_quality"]
    kpi_row([("Silhouette", f"{q['silhouette']:.2f}", "higher = tighter groups"),
             ("Separation ratio", f"{q['separation ratio (between / within)']:.2f}", "between ÷ within distance"),
             ("Agreement with Ward", f"{q['ARI KMeans vs Ward']:.2f}", "adjusted Rand index"),
             ("Bootstrap stability", f"{q['bootstrap ARI (mean)']:.2f}", "mean ARI, 100 resamples")])
    pca = X["store_pca"].reset_index()
    pca["Segment"] = pca.Segment.map(SEGMENT_NAMES)
    a, b = st.columns([3, 2])
    a.plotly_chart(px.scatter(pca, x="PC1", y="PC2", color="Segment", symbol="Type", hover_name="Store",
                              text="Store", title="Stores in PCA space").update_traces(textposition="top center"),
                   use_container_width=True)
    kt = X["store_k_table"].reset_index()
    b.plotly_chart(px.line(kt, x="k", y="silhouette", markers=True, title="Choosing k (silhouette)"),
                   use_container_width=True)
    cols = ["Size", "AvgWeeklySales", "SalesCV", "HolidayLift", "Q4Share", "YoYGrowth",
            "MarkDownIntensity", "Temperature", "Unemployment", "CPI"]
    table = seg.groupby("SegmentName")[cols].mean()
    table.insert(0, "stores", seg.groupby("SegmentName").size())
    st.dataframe(table.style.format("{:,.3f}").format({"stores": "{:.0f}", "Size": "{:,.0f}",
                                                       "AvgWeeklySales": "${:,.0f}"}),
                 use_container_width=True)
    st.dataframe(pd.crosstab(seg.SegmentName, seg.Type), use_container_width=True)

# ---------------------------------------------------------------- basket
with tabs[4]:
    section("Market basket analysis (department level)")
    st.markdown("A **basket** = one store in one week. A department is *in* the basket when its share of "
                "the store's sales is ≥ 15% above its usual share. Rules mined with **FP-Growth**; "
                f"**{R['n_rules']} strong rules** (confidence ≥ 0.5, lift ≥ 1.5).")
    min_lift = st.slider("Minimum lift", 1.5, 3.7, 2.5, 0.1)
    show = rules[rules.lift >= min_lift]
    st.dataframe(show.style.format({"support": "{:.3f}", "confidence": "{:.2f}", "lift": "{:.2f}"}),
                 use_container_width=True, hide_index=True)
    st.info("**Cross-sell idea:** promote the left-hand (driver) department and place the right-hand "
            "department next to it or on the same flyer, instead of discounting both. "
            "Groups found: Depts 24-31-33 (+41) all year; Depts 5-27-55-72-59 in the holiday season.")

# ---------------------------------------------------------------- forecast
with tabs[5]:
    section("Demand forecasting (test window May – Oct 2012, unseen by the models)")
    tab = res.pivot_table(index="model", columns="fold", values="WMAE").round(0)
    tab["WAPE % (fold 2)"] = res[res.fold.str.startswith("Fold 2")].set_index("model")["WAPE_%"].round(1)
    st.dataframe(tab.sort_values(tab.columns[1]).style.format("{:,.1f}", na_rep="–"), use_container_width=True)
    st.caption("WMAE = mean absolute error with holiday weeks weighted ×5. WAPE = total error ÷ total sales.")

    models = ["HGB short-term (1-step)", "HGB long-term (26 wk)", "Blend: HGB long + seasonal naive",
              "Seasonal naive (last year)"]
    s1, s2, s3 = st.columns([1, 1, 2])
    level = s1.radio("Level", ["Chain total", "Store", "Store + department"])
    picked = s3.multiselect("Models", models, default=models[:3])
    if level == "Chain total":
        d = fc.groupby("Date")[["Weekly_Sales", *models]].sum()
        title = "All stores"
    else:
        store = s2.selectbox("Store", sorted(fc.Store.unique()), key="fc_store")
        d = fc[fc.Store == store]
        title = f"Store {store}"
        if level == "Store + department":
            dd = sorted(d.Dept.unique())
            dept_sel = s2.selectbox("Department", dd, key="fc_dept")
            d = d[d.Dept == dept_sel]
            title += f" · Dept {dept_sel}"
        d = d.groupby("Date")[["Weekly_Sales", *models]].sum()
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d.Weekly_Sales, name="actual", line=dict(color="#111827", width=3))
    for m in picked:
        fig.add_scatter(x=d.index, y=d[m], name=m)
    fig.update_layout(title=title, yaxis_title="$ per week")
    st.plotly_chart(fig, use_container_width=True)
    if picked:
        err = {m: (d[m] - d.Weekly_Sales).abs().sum() / d.Weekly_Sales.abs().sum() * 100 for m in picked}
        st.write("Error (WAPE %) for this selection:",
                 pd.Series(err).round(1).rename("WAPE %").to_frame().T)

# ---------------------------------------------------------------- external
with tabs[6]:
    section("How CPI, unemployment, fuel price and temperature move sales")
    ols = pd.DataFrame(R["panel_ols"]).T
    ols.columns = ["coef", "p-value", "% change per +1 unit"]
    ols.index = ols.index.map({"Temp10": "Temperature (per 10°F)", "Temp10_sq": "Temperature² (per 10°F)",
                               "Fuel_Price": "Fuel price ($)", "CPI": "CPI", "Unemployment": "Unemployment (pp)",
                               "logMD": "log markdown spend", "t": "Trend (per year)"})
    ols["significant (p < 0.05)"] = ols["p-value"] < 0.05
    a, b = st.columns([3, 2])
    a.markdown("**Panel regression** - log store sales, store + week-of-year fixed effects, clustered SE")
    a.dataframe(ols.style.format({"coef": "{:.4f}", "p-value": "{:.3f}", "% change per +1 unit": "{:+.2f}"}),
                use_container_width=True)
    kpi_row([("Forecast without external factors", f"+${R['ext_ablation_wmae_delta']:.0f}", "WMAE worse, ≈ +3%")], where=b)
    b.markdown("- **Temperature:** sales peak near **74°F**\n- **Unemployment:** +1 pp ≈ **−2.8%** sales\n"
               "- **Fuel price, CPI, markdown spend:** no significant effect on total store sales")
    sw["TempBand"] = pd.cut(sw.Temperature, [-10, 30, 45, 60, 75, 90, 110],
                            labels=["<30°F", "30-45", "45-60", "60-75", "75-90", ">90°F"])
    sw["SalesIdx"] = sw.Sales / sw.groupby("Store").Sales.transform("median")
    nh = sw[(sw.IsHoliday == 0) & sw.Date.dt.month.isin([1, 2, 3, 6, 7, 8, 9])]
    tb = nh.groupby("TempBand", observed=True).SalesIdx.mean().reset_index()
    a.plotly_chart(px.bar(tb, x="TempBand", y="SalesIdx", title="Sales index by temperature (1 = store median)",
                          range_y=[0.9, 1.05]), use_container_width=True)
    imp = X["permutation_importance"].reset_index()
    imp.columns = ["feature", "importance"]
    ext = {"Temperature", "Fuel_Price", "CPI", "Unemployment", "TotalMarkDown", "HasMarkDown",
           "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"}
    imp["type"] = imp.feature.map(lambda f: "external" if f in ext else "history / calendar")
    b.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="importance", y="feature", color="type", orientation="h",
                          title="Permutation importance (MAE increase)"), use_container_width=True)

# ---------------------------------------------------------------- strategy
with tabs[7]:
    section("Personalized strategies by segment")
    md = X["markdown_response"].copy()
    md.index = md.index.map(SEGMENT_NAMES)
    a, b = st.columns(2)
    a.markdown("**YoY growth by markdown depth** (deep − light = how much markdowns pay off)")
    a.dataframe(md.style.format("{:+.2f}").background_gradient(subset=["deep − light (pp)"], cmap="Greens"),
                use_container_width=True)
    ss = X["safety_stock_weeks"].copy()
    ss.index = ss.index.map(SEGMENT_NAMES)
    ss.columns = [DEPT_CLUSTER_NAMES.get(int(c_), c_) for c_ in ss.columns]
    b.markdown("**Safety stock, weeks of demand** (95% service, 1-week lead time)")
    b.dataframe(ss.style.format("{:.2f}").background_gradient(cmap="Oranges"), use_container_width=True)

    st.markdown("""
| segment | marketing | inventory |
|---|---|---|
| **Flagship core** | standard holiday campaigns; benchmark within segment | lean on steady departments, build holiday stock early |
| **Value-seeking, holiday-driven** | value / essentials messaging; strong holiday push | extra buffer for seasonal departments (highest safety stock) |
| **Growing warm-region** | avoid promotions in >75°F weeks; candidate for range expansion | plan for growth: raise base orders |
| **Promotion-driven seasonal** | **put most markdown budget here** (+4 pp growth) | biggest Q4 share → pre-build stock by early Nov |
| **Steady neighbourhood** | **cut markdowns** (+0.8 pp only); everyday low price | lowest buffers, regular replenishment |
""")
    st.markdown("""
**Across the chain**
- Use the **1-week forecast** for replenishment and the **blended 26-week forecast** for buying.
- The real peaks are **Thanksgiving and the week before Christmas**, not the flagged Christmas week.
- Bundle associated departments (24-31-33, 5-27-55-72-59) and discount only the driver department.
- Treat a sudden drop in a normal week (anomaly detector) as a possible **stock-out** to fix within the week.

**Real-world challenges:** no receipt-level data, anonymised markdowns that start only in Nov 2011,
demand drift (retrain monthly), new stores with no history (start from segment averages).
""")
