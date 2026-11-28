# Video presentation – talking points (≈15 min)

Show the notebook, or the matching figure in `reports/figures`, while you talk.

## 1. Introduction (1.5 min)
- "I built an integrated retail analytics system for a chain of 45 stores with 81 departments, using 2.7 years of weekly sales."
- The two goals are **store optimization** and **demand forecasting**.
- The business problems it solves: how much stock to order, where to spend markdown money, how to plan holidays, and which stores to treat alike.
- It uses four ML techniques that work together: **anomaly detection, segmentation, forecasting and association analysis**.

## 2. Problem understanding (2 min)
- In retail, too much stock means markdowns and tied-up cash, and too little means empty shelves. Both cost the most in holiday weeks.
- Planning is hard because sales are very seasonal, a few weeks carry a big share of the year, and every store is different.
- External factors matter because a store in a high-unemployment or hot region behaves differently, and the economy shifts demand.
- ML turns 420k rows into decisions: a forecast for every store-department, groups of similar stores, and evidence on what drives sales.

## 3. Data understanding & feature engineering (2 min) → figures 01, 02
- The variables are sales, markdowns (5 types), store type and size, and the economy and weather: CPI, unemployment, fuel price and temperature.
- Store size is the biggest driver (correlation 0.85), and the top 10 departments make up 46% of sales.
- Missing values: the markdowns only start in Nov 2011, so missing means "not recorded". I filled them with 0 and added a flag. CPI and unemployment are only missing after sales end, so I forward-filled them per store.
- Key features I built:
  - **IsPreChristmas**: the flagged Christmas week is actually the week *after* Christmas.
  - Same week last year (lag-52), plus last 1, 2 and 4 weeks.
  - Holiday names and weeks to Christmas.
  - Encodings computed on the training data only, so nothing leaks.
- Why it matters: bad inputs mean a model learns holiday spikes or data glitches as normal patterns.

## 4. Anomaly detection & time-based analysis (2.5 min) → figures 03–07
- **Detector:** each week is compared with the rolling median of its neighbouring weeks and scaled by the MAD. It is robust because spikes don't distort the median.
- **Validated** by planting 3,000 fake anomalies: F1 0.94, against 0.72 for a normal z-score. It catches 98% of sudden drops, where the normal z-score catches only 38%.
- **Business view:** 5% of weeks are anomalous, and most of them are holidays. 38% of pre-Christmas weeks and 27% of Thanksgiving weeks are flagged, against 3.5% of normal weeks. Isolation Forest agrees: 80% of unusual store-weeks are holiday weeks.
- **Handling:** I **kept** the holiday spikes because they are real demand, and capped 13k ordinary-week outliers. Total volume changed by only 0.5%.
- **Time series:**
  - Seasonal strength is 0.99, and sales correlate 0.93 with last year.
  - Pre-Christmas week is +51% and Thanksgiving +43%, while the flagged Christmas week is −6%.

## 5. Forecasting, segmentation & pattern discovery (2 min) → figures 10–15
- **Forecasting:**
  - Gradient boosting trained on calendar, holiday, store, external and last-year features.
  - Tested on two unseen 26-week windows.
  - The 1-week model has 8.1% error.
  - For 26 weeks, a blend of the model with last year's sales works best, and the chain total is within 2% of actual sales.
- **Segmentation:**
  - Five store segments, for example "promotion-driven seasonal" (all Type B) and "steady neighbourhood" (small stores).
  - Departments group by seasonal shape: steady core, holiday peakers, extreme December and spring.
- **Market basket:**
  - Store-weeks are the baskets, and a department is "hot" when it sells above its usual share.
  - FP-Growth found 149 rules. Examples: Depts 24-31-33 move together (lift 3.7), and 5-27-55-72 form a holiday-gift group.

## 6. External factors & strategy (2 min) → figures 16–19
- Temperature: sales rise up to about 74°F and then drop.
- Unemployment: +1 point means −2.8% sales.
- Fuel price, CPI and total markdown spend have no significant effect once seasonality is removed.
- How I used them: as model features (removing them makes the forecast 3% worse) and in a panel regression with store and week effects.
- Strategy:
  - Put markdowns into promotion-driven segment 3 (+4 pp growth) and cut them in segment 4 (+0.8 pp).
  - Use value messaging in high-unemployment stores.
  - Bundle associated departments.
  - Set safety stock by segment and department type.
  - Build holiday stock by early November.

## 7. Evaluation, challenges & optimization (1.5 min)
- **Forecasting:** WMAE (holiday weeks count 5×), WAPE and RMSE on rolling time folds, always compared against naive baselines.
- **Segmentation:** silhouette, Davies-Bouldin, separation ratio, agreement with Ward clustering and bootstrap stability.
- **Challenges:**
  - Noisy holiday spikes.
  - Mixed objectives (forecasting vs segmentation).
  - Anonymised markdowns that only start in Nov 2011.
- **What I improved along the way:**
  - The pre-Christmas feature.
  - Encodings that use training data only.
  - A blend that beats last year's sales in both folds.
  - Choosing k for interpretability, not just the highest silhouette.
- **Honest result:** cleaning anomalies did not improve the boosted model, because its absolute-error loss already ignores outliers.

## 8. Learnings & improvements (1.5 min)
- **Learning:** in a multi-part problem each piece feeds the next. Anomaly analysis shaped the features, segments shaped the strategy, and forecast errors set the safety stock.
- **Most valuable insight:** the real peak is the week *before* Christmas, and markdowns pay off in some store segments but not others.
- **Future work:**
  - Receipt-level data for true baskets and personalization.
  - Hierarchical and quantile forecasts.
  - Future markdown plans as model inputs.
  - Monthly retraining.

---

# Follow-up interview questions – model answers

**1. How would you improve demand forecasting accuracy?**
- Add information about the future that is already known: planned markdowns, local events and holiday calendars.
- Train separate holiday models and use quantile forecasts.
- Use hierarchical reconciliation so store, department and chain totals agree.
- Tune hyperparameters with time-series cross-validation, and blend different model types. Blending already beat last year's sales in both of my folds.
- With more history, try deep models such as N-BEATS or a Temporal Fusion Transformer.

**2. Why is anomaly detection important before forecasting?**
- A forecaster learns whatever is in the history. A one-off spike or stock-out would be learned as a pattern.
- Detection also separates *real* events, like holidays, from glitches. I kept holiday spikes and capped the rest.
- In my project the robust-loss model was already fairly resistant to outliers, but cleaning still matters for simple methods, segment profiles and safety-stock estimates.

**3. How do external factors affect retail performance?**
- In this data, temperature has an inverted-U effect with a peak near 74°F, and higher unemployment lowers sales (−2.8% per point).
- Fuel price and CPI showed no significant effect once store and season were controlled for.
- They are second-order compared with holidays and store size, but they still improved the forecast by about 3%.

**4. How would you validate your segmentation quality?**
- Internal metrics: silhouette, Davies-Bouldin, Calinski-Harabasz and the between/within distance ratio.
- Stability: bootstrap ARI, and agreement with a different algorithm (Ward).
- Business checks: do the segments differ on things that matter, such as markdown response and forecast error? Can managers act on them?
- Ideally, an A/B test of segment-specific strategies.

**5. How would this system help a retailer make better decisions?**
- Weekly forecasts per store-department drive ordering, and safety stock is sized to forecast error.
- Segments decide where markdown money goes and how each store is benchmarked.
- Association rules guide bundles and store layout.
- The anomaly monitor flags stock-outs or data problems early.
- Together these mean fewer stock-outs, fewer wasted markdowns and better holiday plans.
