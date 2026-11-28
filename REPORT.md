# Integrated Retail Analytics for Store Optimization and Demand Forecasting

**Project report** · all numbers come from `notebooks/retail_analytics.ipynb` (run end to end, seed 42).

## 1. Problem and objective

A retailer with **45 stores and 81 departments** wants to know:
- how much each store and department will sell (so it can order the right stock),
- which stores and departments behave alike (so it can plan for groups rather than one store at a time),
- what drives sales (holidays, markdowns, the economy, the weather),
- and what to do about it: inventory, marketing and store decisions.

Getting this wrong is expensive. Too much stock means markdowns and wasted cash. Too little means empty shelves and lost sales, which hurts most in the holiday weeks that matter most.

## 2. Data

| file | grain | rows | key columns |
|---|---|---|---|
| sales.csv | store × dept × week | 421,570 | Weekly_Sales, IsHoliday |
| features.csv | store × week | 8,190 | Temperature, Fuel_Price, MarkDown1-5, CPI, Unemployment |
| stores.csv | store | 45 | Type (A 22 / B 17 / C 6), Size |

The data covers 5 Feb 2010 to 26 Oct 2012 (143 weeks), with 3,331 store-department series.

**Data understanding**
- Store size explains most of the gap between stores (correlation 0.85 with weekly sales). Type A stores average $1.38M a week, B $0.82M and C $0.47M.
- The top 10 departments bring in 46% of revenue.
- MarkDown1-5 are 51–64% missing. They only start on **11 Nov 2011**, so "missing" means "not recorded yet", not random gaps.
- CPI and Unemployment are 7% missing, but only in 2013, which is after the last sales week.
- 1,285 weeks have negative sales (more returns than sales).

![distributions](reports/figures/01_distributions.png)

## 3. Preprocessing and feature engineering

| step | what we did | why |
|---|---|---|
| Markdowns | NaN → 0, plus `HasMarkDown`, `MarkDownPeriod` flags and `TotalMarkDown`; 44 negative values → 0 | separates "no promotion" from "not recorded" |
| CPI / Unemployment | forward-fill per store | gaps only after sales end |
| Negative sales | flagged; set to 0 in the cleaned target | returns are not demand |
| Holiday features | Super Bowl / Labor Day / Thanksgiving / Christmas flags, **`IsPreChristmas`**, `WeeksToChristmas` | the real peak is the week *before* the flagged Christmas week |
| Store features | type code, size band | store size drives demand |
| History features | `Lag52` (same week last year), last 1/2 weeks, 4-week average | yearly pattern is very strong |
| Target encodings | store-dept mean/median/std, dept × week seasonal index, store × week index, **computed on training data only** | no leakage |

## 4. Anomaly detection

**Method.** For each store-department series, every week is compared with the rolling median of the 7 weeks around it. The gap is scaled by the MAD (median absolute deviation) to give a robust z-score. A week is flagged when |z| > 3.5 and the gap is more than $1,000.

**How well it works.** We planted 3,000 fake anomalies and checked how many the detector found:

| detector | precision | recall | F1 |
|---|---|---|---|
| **Robust rolling-median MAD** | **0.90** | **0.995** | **0.94** |
| Naive mean/std z-score | 0.72 | 0.73 | 0.72 |

The naive method misses 62% of sudden **drops**, because the holiday peaks inflate its standard deviation. The robust method catches 98% of them.

**Findings.** 5.0% of store-dept weeks are anomalous (17,018 spikes and 4,186 drops). Most of these are **real holiday demand, not errors**:
- 38% of pre-Christmas department-weeks are flagged, and 27% of Thanksgiving weeks, against 3.5% of normal weeks.
- 43% of all spikes fall in holiday weeks, which are only 10% of the calendar.
- Isolation Forest on store-weeks agrees: 80% of the most unusual store-weeks are Thanksgiving or Christmas weeks.

**Handling.** Holiday spikes are kept, because they are demand the business has to plan for. 13,159 ordinary-week anomalies are capped to the expected range, and negative sales are set to 0. Total sales volume changes by only −0.5%.

![anomalies](reports/figures/03_anomalies_over_time.png)

## 5. Time-series analysis

- **Seasonal strength is 0.99** (STL decomposition), and sales correlate 0.93 with the same week last year. The trend is flat, about $47M → $48.5M per week.
- Holiday lift compared with a normal week:

| week | lift |
|---|---|
| Pre-Christmas week | **+51%** |
| Thanksgiving | **+43%** |
| Super Bowl | +5% |
| Labor Day | +2% |
| Christmas (flagged week) | **−6%** |

- In some departments the Thanksgiving lift is huge: Dept 72 +437%, Dept 18 +388%, Depts 55 and 5 +289%.
- Year-on-year growth (Feb–Oct 2012 vs 2011) was A +2.1%, B +2.9% and C +4.9%.
- The ADF test gives p < 0.001, so the series is stationary around its yearly pattern. That makes last-year lags and seasonal models the right tools.

![chain](reports/figures/05_chain_sales.png)

## 6. Segmentation

**Stores.** Each store is described by its behaviour: size, sales level, volatility, holiday lift, Q4 share, growth, markdown intensity, temperature, unemployment and CPI. `Type` is left out on purpose so we can compare against it afterwards. We tested KMeans for k = 2–8 and picked **k = 5**.

| segment | stores | profile |
|---|---|---|
| 0 Flagship core | 13 (11 A) | largest stores, cooler regions, average behaviour |
| 1 Value-seeking, holiday-driven | 4 (10, 12, 28, 34) | unemployment ≈ 11%, low CPI, strong holiday lift |
| 2 Growing warm-region | 10 (7 A) | warm, high CPI, fastest growth |
| 3 Promotion-driven seasonal | 10 (all B) | most volatile, biggest Q4 share, most markdowns |
| 4 Steady neighbourhood | 8 (6 C + small A 33, 36) | small, stable, low holiday lift |

**Segmentation quality**

| metric | value |
|---|---|
| silhouette | 0.24 |
| Davies-Bouldin | 1.24 |
| separation ratio (between / within) | 1.96 |
| agreement with Ward clustering (ARI) | 0.62 |
| bootstrap stability (mean ARI, 100 × 80% samples) | 0.66 |

k = 2 scores a higher silhouette (0.40), but it only separates small C stores from all the rest, which is too coarse for strategy. We chose k = 5 because it gives groups the business can act on, and they are still stable and well separated.

![segments](reports/figures/10_store_segments_pca.png)

**Departments.** We clustered departments by their 52-week seasonal shape (k = 4, silhouette 0.40):
- **Steady core**: 53 departments, 78% of sales, peak only 1.7× the trough.
- **Holiday peakers**: 19 departments, 20% of sales, 4.9× peak in week 51.
- **Extreme seasonal**: Depts 18 and 59, with a 43× December peak.
- **Spring/summer**: Depts 16 and 56, with a 16× peak in late May.

## 7. Market basket analysis

There are no till receipts, so each **store-week is treated as a basket**. A department counts as "in the basket" when its share of that store's sales is at least 15% above its usual share. Using the share removes the effect of overall store traffic. FP-Growth then finds **149 strong rules** (confidence ≥ 0.5, lift ≥ 1.5).

- **Depts 24, 31, 33 (+41)** move together all year. When 31 and 33 are hot, 24 is hot 90% of the time (lift 3.7).
- **Depts 5, 27, 55, 72, 59** form a holiday-gift group. For example, 5 + 59 → 55 has 88% confidence and lift 3.3.
- **Cross-sell plan:** put the "driver" department on promotion and place the linked department next to it or on the same flyer, instead of discounting both.

## 8. Demand forecasting

We used two rolling-origin folds. Each one forecasts **26 weeks** the model has never seen: a holiday fold (Nov 2011–Apr 2012) and a summer fold (May–Oct 2012). Every model is scored against the **raw** sales.

| model | WMAE fold 1 | WMAE fold 2 | WAPE fold 2 |
|---|---|---|---|
| Store-dept mean | 3,864 | 2,590 | 16.1% |
| Seasonal naive (last year) | 2,103 | 1,715 | 10.8% |
| HGB long-term (26 wk) | 2,131 | 1,553 | 9.7% |
| **Blend HGB + seasonal naive (26 wk)** | **2,000** | **1,529** | **9.5%** |
| Last-week naive (1 wk) | 4,057 | 1,575 | 9.5% |
| **HGB short-term (1 wk)** | **1,933** | **1,306** | **8.1%** |

- **Short-term:** the 1-week HGB is the best model overall, 17–52% better than the last-week baseline.
- **Long-term:** the blend is the only 26-week model that beats last year's sales in both folds.
- **Chain total:** the 26-week HGB is within **2.0% MAPE** of actual totals, better than Holt-Winters (2.6%) and seasonal naive (2.5%).
- **Honest note on anomaly cleaning:** the boosted model uses an absolute-error loss, which already ignores outliers. Training it on raw sales gave practically the same accuracy (about 1% different).

![forecast](reports/figures/14_forecast_chain.png)

## 9. External factors

This is a panel regression of log store sales, with store and week-of-year fixed effects, a trend term and errors clustered by store (R² 0.98).

| factor | effect | significant? |
|---|---|---|
| Temperature | sales rise up to about **74°F**, then fall | yes (p < 0.001) |
| Unemployment | +1 pp → **−2.8% sales** | yes (p = 0.02) |
| Fuel price | +$1 → +1.1% | no (p = 0.50) |
| CPI | ≈ 0 | no (p = 0.89) |
| Markdown spend (log) | ≈ 0 on total store sales | no (p = 0.29) |

- External factors are **second-order drivers**. Within a store their correlation with sales is at most 0.11.
- They still improve the forecast: removing them makes the 26-week model **3.1% worse** (WMAE +$48).

## 10. Personalization and inventory

**Markdown response by segment.** We compared year-on-year growth in deep-markdown weeks with light-markdown weeks:
- Segment 3 (promotion-driven): **+4.0 pp**
- Segments 0 and 1: ≈ +2.6 pp
- Segment 4 (steady neighbourhood): **+0.8 pp**

**Safety stock** for a 95% service level and a 1-week lead time:
- steady core departments: ≈ 0.16 weeks of demand
- holiday peakers: ≈ 0.25 weeks
- extreme-seasonal departments: up to 1.15 weeks

## 11. Strategy

**Inventory**
- Use the 1-week forecast for replenishment and the blended 26-week forecast for buying.
- Set safety stock by segment × department cluster.
- Build holiday stock by early November, because the peak is Thanksgiving and the week *before* Christmas.

**Marketing**
- Move markdown budget toward segment 3 and holiday weeks, and away from segment 4.
- Use value messaging in high-unemployment segment 1.
- Bundle and place together the associated departments (24-31-33 and 5-27-55-72-59).

**Store optimization**
- Benchmark each store against its own segment.
- Segment 2 (growing, warm region) is the candidate for more space and range.

**Challenges**
- There is no receipt-level data.
- Markdowns are anonymised and only start in Nov 2011.
- Demand will drift over time, so the models need retraining every month.
- New stores and departments have no history, so they start from their segment average.
- Forecasts only help once they are wired into ordering systems. Start with a pilot in one segment.

## 12. Future improvements

- Item-level transaction data, for true market baskets and personal recommendations.
- Hierarchical forecasting so store, department and chain totals add up.
- Holiday-specific models and quantile forecasts (P10/P90) to set safety stock directly.
- Known future markdown plans and local events as inputs.
- Weekly monitoring of the anomaly detector and a monthly retraining pipeline.
