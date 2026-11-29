# Integrated Retail Analytics for Store Optimization and Demand Forecasting

A retail analytics project that combines anomaly detection, time-series analysis, segmentation, market basket analysis and demand forecasting on weekly sales from 45 stores. The goal is to help a retailer order the right stock, spend markdown money where it works, and plan each group of stores in the way that suits it.

> **Learning project:** the dataset is historical (Feb 2010 – Oct 2012) and anonymised: departments are numbers and the five markdown types are unnamed. The strategies below are recommendations to test with a pilot, not instructions to apply chain-wide.

| | |
|---|---|
| **Project type** | Unsupervised + regression + time series (with EDA) |
| **Contribution** | Individual |
| **Team member** | Pranati Pradhan |
| **GitHub** | https://github.com/pranatipradhanwork-alt/retail-analytics-demand-forecasting |

## Business context

A retail chain makes thousands of small decisions every week: how much stock each department in each store should order, which stores get promotions, and how much extra to prepare for the holidays. If a store orders too much, cash is tied up in stock that later has to be marked down. If it orders too little, shelves go empty and customers buy elsewhere. Both mistakes cost the most in the few holiday weeks that carry a big share of the year's sales.

Two things make these decisions hard. First, sales are strongly **seasonal**, so a simple average is misleading. Second, **stores are not alike**. A large store in a cold region with low unemployment behaves very differently from a small store in a warm region, so one rule for every store wastes money. External conditions such as unemployment, temperature, fuel prices and inflation shift demand too. And without customer receipts, the business can't directly see which products are bought together.

Analytics helps by turning weekly sales history into a forecast for every store and department, groups of similar stores, evidence on what really drives sales, and strategies the business can act on.

## Problem statement

The data has weekly sales for 45 stores and 81 departments (421,570 rows). It comes with store type and size, and weekly temperature, fuel price, CPI, unemployment, five markdown (promotion) amounts and holiday flags. The task is to:

1. detect unusual sales weeks and decide which are errors and which are real demand,
2. analyse trends, seasonality and holiday effects over time,
3. segment stores and departments, and measure how good the segments are,
4. infer which departments sell together, without transaction data,
5. forecast weekly sales per store and department, short term and long term,
6. measure how external factors affect sales and forecasts,
7. turn the findings into inventory, marketing and store strategies.

Success criteria:
- Forecasts are judged on weeks the model never saw, using **WMAE** (holiday weeks weighted ×5, because errors there cost the most) and **WAPE**, and they must beat simple baselines such as "same week last year".
- Segments must be well separated, stable and useful to act on, judged by silhouette, Davies-Bouldin, separation ratio and bootstrap stability.
- No information from the test period may leak into training. Every average and encoding is computed on training weeks only.

## Project summary

This project builds an integrated analytics system for a 45-store retail chain. It finds unusual sales weeks, explains the seasonal pattern, groups similar stores and departments, finds departments that sell together, forecasts weekly demand, measures the effect of the economy and weather, and turns all of it into strategy.

**Data.** There are three files: weekly sales per store and department (421,570 rows, 3,331 series, 143 weeks), weekly store features (8,190 rows), and store type and size (45 stores: 22 Type A, 17 B, 6 C). Store size is the strongest driver of sales (correlation 0.85), and the top 10 departments make up 46% of revenue. The MarkDown columns are 51–64% missing because promotions were only recorded from **11 Nov 2011**, so they were filled with 0 and flagged. CPI and unemployment are missing only in 2013, after the sales data ends, so they were forward-filled per store. 1,285 weeks have negative sales (returns larger than sales); these were flagged and set to 0 in the cleaned target.

**Feature engineering.** The key new feature is **IsPreChristmas**. The dataset's "Christmas" flag marks the week *after* Christmas, but the real peak is the week before. Other features are named holiday flags, weeks to Christmas, last year's sales for the same week, last 1–4 weeks' sales, total markdown, store size band, and store × department and department × week averages computed on training data only.

**Anomaly detection.** Each store-department week is compared with the rolling median of the 7 weeks around it and scaled by the median absolute deviation. When 3,000 fake anomalies were planted, this robust detector found **99.5% of them with 90% precision (F1 0.94)**, against F1 0.72 for a normal z-score. About 5% of weeks are anomalous, and most are real holiday demand: 38% of pre-Christmas and 27% of Thanksgiving department-weeks are flagged, against 3.5% of normal weeks. Isolation Forest on store-weeks agreed, with 80% of its anomalies in holiday weeks. Holiday spikes were kept, and 13,159 ordinary-week outliers were capped.

**Time series.** STL seasonal strength is **0.99** and sales correlate 0.93 with the same week last year, while the trend is almost flat. The pre-Christmas week lifts sales **+51%** and Thanksgiving **+43%**; the flagged Christmas week is −6%.

**Segmentation.** KMeans on store behaviour (size, sales, volatility, holiday lift, Q4 share, growth, markdown intensity, regional economy) gives **5 store segments**: Flagship core, Value-seeking holiday-driven, Growing warm-region, Promotion-driven seasonal (all Type B), and Steady neighbourhood. The quality scores are silhouette 0.24, separation ratio 2.0, agreement with Ward clustering 0.62 and bootstrap stability 0.66. Departments form 4 seasonal groups: steady core (78% of sales), holiday peakers, extreme December, and spring/summer.

**Market basket.** Each store-week is treated as a basket of departments selling above their usual share. FP-Growth found **149 strong rules** (lift up to 3.7). Departments 24, 31 and 33 move together all year, and departments 5, 27, 55, 72 and 59 form a holiday-gift group.

**Forecasting.** Gradient boosting (HistGradientBoosting) was tested on two unseen 26-week periods. The **1-week model has 8.1% WAPE**, 17–52% better than repeating last week. For 26 weeks ahead, a **blend of the model and last year's sales** beat last year's sales alone in both periods, and the chain-total forecast is within **2.0% MAPE**, better than Holt-Winters (2.6%).

**External factors.** A panel regression with store and week effects shows sales rise with temperature up to about **74°F** and then fall, and +1 point of unemployment means about **−2.8% sales**. Fuel price, CPI and markdown spend had no significant effect on total store sales. Removing the external factors makes the forecast about 3% worse.

**Personalization.** Deep-markdown weeks grow **+4.0 pp** more than light ones in promotion-driven stores, but only **+0.8 pp** in steady neighbourhood stores. Safety stock for 95% service ranges from about 0.16 weeks of demand for steady departments to over 1 week for extreme seasonal ones.

**Deployment.** The results are served in an 8-tab Streamlit dashboard, where anyone can explore anomalies, segments, rules and forecasts by store and department.

## Live demo

Open the [Retail Analytics dashboard](https://retail-analytics-demand-forecasting.streamlit.app/). It reads the results the notebook saved, so it loads in seconds and nothing is retrained online.

## Project results

| area | result |
|---|---|
| Anomaly detection | robust MAD detector **F1 0.94** on planted anomalies (normal z-score 0.72) |
| Seasonality | STL seasonal strength **0.99**; pre-Christmas week **+51%**, Thanksgiving **+43%** |
| Store segments | 5 segments, silhouette 0.24, separation ratio 2.0, bootstrap ARI 0.66 |
| Market basket | 149 strong department rules, lift up to **3.7** |
| Forecasting | 1-week model **WAPE 8.1%**; 26-week chain total within **2.0% MAPE** |
| External factors | temperature (peak ≈ 74°F) and unemployment (−2.8% per pp) are significant |

## Conclusion

The project shows that the chain's sales are driven mainly by **store size and the yearly calendar**, especially Thanksgiving and the week *before* Christmas, with temperature and unemployment as smaller but real effects. Most "anomalies" are holiday demand that must be planned for, not removed. Stores fall into five behaviour groups that cut across the official A/B/C types, and markdowns pay off clearly in promotion-driven stores but hardly at all in steady neighbourhood stores.

For the business this means:
- use the **1-week forecast** for weekly ordering and the **blended 26-week forecast** for buying and staffing,
- set **safety stock by segment and department type** instead of one rule for every store,
- **move markdown budget** from steady stores to promotion-driven stores and holiday weeks,
- **bundle and place together** departments that sell together, discounting only the one that brings in traffic,
- build holiday stock by **early November**.

Together these should reduce stock-outs and wasted markdowns.

## Workflow

1. Load, merge and understand the three files; handle missing markdowns, CPI and unemployment, and negative sales.
2. Engineer holiday, calendar, store, lag and training-only encoding features.
3. Detect anomalies per store-department series, validate the detector, interpret causes, and cap only the non-holiday outliers.
4. Analyse trend and seasonality (STL, ACF, ADF) and holiday lift.
5. Segment stores and departments, then evaluate the segments' quality and stability.
6. Mine department association rules from store-week baskets.
7. Forecast with baselines, gradient boosting, a blend and Holt-Winters on rolling time folds.
8. Measure external factors with a panel regression, an ablation test and permutation importance.
9. Derive segment-specific markdown and safety-stock strategies, and publish the dashboard.

## Repository contents

- [Notebook](notebooks/retail_analytics.ipynb): the full analysis with outputs, findings and strategy (`retail_analytics.py` is the same notebook as plain Python).
- [Report](REPORT.md): the detailed write-up with figures.
- [Dashboard](app/streamlit_app.py): the 8-tab Streamlit app (packages in `app/requirements.txt`).
- [Helper functions](src/retail_utils.py): data loader, calendar features, anomaly detector and metrics.
- `reports/`: all charts, saved results (`results.json`, segments, rules, forecast scores) and the dashboard data.
- `data/`: the three source CSV files.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `notebooks/retail_analytics.ipynb` in VS Code, pick the `.venv` kernel and click **Run All** (about 8 minutes). Then start the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Tech stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Statsmodels, MLxtend, Plotly and Streamlit.

## Limitations

There are no receipt-level transactions, so basket rules are department-level co-movements, not item-level purchases. Markdowns are anonymised and only exist from Nov 2011, so their effect is hard to separate from holiday timing. Forecasts were validated on two time folds from one chain and 2.7 years of history. Demand patterns drift, so the models should be retrained regularly and any strategy should be piloted before rollout.
