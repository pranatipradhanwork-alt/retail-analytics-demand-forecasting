# Video script – Integrated Retail Analytics (≈15 minutes)

Read the plain text out loud. Lines in **[brackets]** tell you what to show on screen; don't read them. Speak slowly: this script is about 1,900 words, which takes roughly 15 minutes at a calm pace.

---

## 1. Introduction (1.5 min)

**[Show: dashboard Overview tab, header and KPI tiles]**

Hello, my name is Pranati, and this is my capstone project: Integrated Retail Analytics for Store Optimization and Demand Forecasting.

I worked with the weekly sales of a retail chain: 45 stores, 81 departments in each store, from February 2010 to October 2012. That's about 421,000 rows of data.

The project has two main goals. The first is **store optimization**: understanding which stores behave alike, and where the business should spend its marketing and inventory effort. The second is **demand forecasting**: predicting how much each store and department will sell in the coming weeks.

To do this I combined four machine learning techniques that feed into each other. **Anomaly detection** finds unusual sales weeks. **Segmentation** groups similar stores and departments. **Forecasting** predicts weekly sales. And **association analysis** finds departments that sell together.

At the end, I turned all of this into practical strategies for inventory, marketing and store planning, and built this live dashboard so anyone can explore the results.

---

## 2. Problem understanding (2 min)

**[Stay on Overview, point at the total sales chart]**

Why does this matter for a retailer? Every week, a store manager has to decide how much stock to order. If they order too much, money gets stuck in inventory and the extra stock has to be sold at a discount. If they order too little, the shelves are empty and customers walk out. Both mistakes cost the most in the holiday season, which is exactly when sales are highest. You can see those huge spikes in November and December on this chart.

Planning is hard for three reasons. First, sales are very seasonal, so a normal average is misleading. Second, every store is different: a big store in a cold region does not behave like a small store in a warm region. Third, customer targeting is difficult because we don't have individual customer receipts, only weekly totals.

External factors also matter. When unemployment rises, people spend less. Temperature changes what people buy. Fuel prices and inflation affect household budgets. A good plan has to take these into account, not just past sales.

Machine learning helps by turning 421,000 rows into clear decisions: a forecast for every store and department, groups of similar stores so the business can plan for groups instead of one store at a time, and evidence on what actually drives sales. So before talking about algorithms, the real question is: how do we help the business order the right stock and spend money in the right place?

---

## 3. Data understanding and feature engineering (2 min)

**[Show: notebook section 1 and 2, or REPORT.md data table]**

The data comes in three files. The **sales file** has weekly sales for each store and department. The **features file** has, for each store and week, the temperature, fuel price, five types of markdowns (that is, promotional discounts), CPI, unemployment, and a holiday flag. The **stores file** has the store type, A, B or C, and its size.

A few things stood out. Store size is the biggest single driver: the correlation between size and sales is 0.85. Sales are also concentrated: the top 10 departments make 46% of all revenue.

Then I handled missing values. The markdown columns are 50 to 64% missing, but when I checked the dates, they only start in November 2011. So "missing" really means "not recorded yet", not random gaps. I filled them with zero and added a flag, so the model can tell "no promotion" apart from "promotion not recorded". CPI and unemployment were missing only in 2013, after the sales data ends, so I simply carried the last value forward for each store. I also found 1,285 weeks with negative sales, which means returns were bigger than sales that week. I flagged them and set them to zero in the cleaned target.

For feature engineering, the most important feature I built is called **IsPreChristmas**. The dataset flags the week ending around 30 December as the Christmas week, but that is actually the week *after* Christmas. The real shopping peak is the week before. I also built holiday name flags, weeks until Christmas, last year's sales for the same week, recent weeks' sales, and store and department averages. I calculated those averages only on the training data, so no information from the future leaks into the model.

Preprocessing is critical because a model learns whatever is in the data. If we feed it glitches or confusing missing values, it learns the wrong patterns.

---

## 4. Anomaly detection and time-based analysis (2.5 min)

**[Show: dashboard Anomalies tab; pick Store 1, Dept 72]**

Next, anomaly detection. For each of the 3,331 store-department series, I compared every week with the **rolling median** of the seven weeks around it. That's the "expected" line you see here. Then I measured how far the actual value is from that, scaled by the median absolute deviation. I chose medians instead of averages because a big spike pulls an average up, but it doesn't move a median. A week is flagged when this robust score is above 3.5 and the gap is more than 1,000 dollars.

How do I know it works? There were no labelled anomalies, so I planted 3,000 fake ones, some sudden spikes and some sudden drops, and checked how many the detector found. It found 99.5% of them with 90% precision, an F1 score of 0.94. A normal z-score method only reached 0.72. The biggest difference was on drops: my method caught 98%, while the normal method caught only 38%, because the holiday peaks confuse it.

**[Point at the bar chart "Anomalies are mostly holiday demand"]**

The most important part is the business interpretation. About 5% of weeks were flagged, but most of them are not errors. 38% of pre-Christmas weeks and 27% of Thanksgiving weeks are anomalous, compared to only 3.5% of normal weeks. An Isolation Forest on whole store-weeks agreed: 80% of the most unusual weeks were Thanksgiving and Christmas.

So I treated them differently. Holiday spikes are real demand, so I **kept** them. The other 13,000 unusual weeks in ordinary periods were capped to a normal range, because they are more likely stock-outs or data glitches. The total sales volume changed by only half a percent.

**[Switch to Seasonality tab]**

For the time-series side, I decomposed total sales with STL. The seasonal strength is 0.99 out of 1, and sales correlate 0.93 with the same week last year. So this business repeats itself every year. The pre-Christmas week lifts sales by 51% and Thanksgiving by 43%, while the officially flagged Christmas week is actually 6% *below* normal, which confirms why that new feature was needed.

---

## 5. Forecasting, segmentation and pattern discovery (2 min)

**[Show: Forecast tab, chain total]**

For forecasting, I used a gradient boosting model, sklearn's HistGradientBoosting, trained on calendar features, holidays, store details, external factors and last year's sales. I tested it on two 26-week periods it had never seen: one holiday period and one summer period.

For short-term planning, the one-week-ahead model has an error of just 8.1%, which is 17 to 52% better than simply repeating last week. For long-term planning over 26 weeks, the best approach was a blend of the model with last year's sales. It beat last year's sales in both test periods. At the level of the whole chain, the 26-week forecast is within 2% of actual sales.

**[Switch to Store segments tab]**

For segmentation, I described each store by its behaviour: size, sales level, volatility, holiday lift, growth, markdown intensity and its regional economy. KMeans found five segments. For example, "Promotion-driven seasonal" is ten Type B stores with the highest markdowns and the biggest holiday share. "Steady neighbourhood" is mostly small Type C stores with very stable sales. I also clustered departments by their seasonal shape: steady core departments, holiday peakers, extreme December departments and spring-summer departments.

**[Switch to Market basket tab]**

We don't have customer receipts, so for market basket analysis I treated each store-week as a basket. A department is "in the basket" when it sells above its usual share that week. FP-Growth found 149 strong rules. For example, departments 24, 31 and 33 rise together all year, and departments 5, 27, 55 and 72 form a holiday-gift group. That gives cross-selling and store layout ideas.

---

## 6. External factors and strategy (2 min)

**[Show: External factors tab]**

To measure external factors properly, I used a panel regression: store sales against temperature, fuel price, CPI, unemployment and markdowns, while controlling for each store and each week of the year. Two factors were significant. Temperature: sales rise up to about 74 degrees Fahrenheit and then fall. Unemployment: one extra percentage point means about 2.8% lower sales. Fuel price, CPI and total markdown spend had no significant effect once seasonality was removed.

So external factors are second-order drivers compared to holidays and store size, but they still help: removing them makes the forecast about 3% worse.

**[Switch to Strategy tab]**

Now the strategy. Markdowns don't work equally everywhere. In promotion-driven stores, deep markdown weeks grew 4 percentage points more than light ones. In steady neighbourhood stores, only 0.8 points. So the markdown budget should move from steady stores to promotion-driven stores and holiday weeks. In high-unemployment stores, the message should focus on value and essentials. Associated departments should be bundled and placed together, discounting only the department that drives traffic. For inventory, safety stock should be set by segment and department type, from as little as 0.16 weeks of demand for steady departments to over one week for extreme seasonal ones. And holiday stock should be ready by early November.

---

## 7. Evaluation, challenges and optimization (1.5 min)

**[Show: Forecast tab results table]**

For forecasting, I used WMAE, where holiday weeks count five times, plus WAPE and RMSE. I always compared against simple baselines, like last year's sales, so the results are honest. For segmentation, I used the silhouette score, the Davies-Bouldin index, the ratio of distance between groups to distance within groups, agreement with a second algorithm, Ward clustering, and bootstrap stability.

The main challenges were noisy holiday spikes, mixed objectives, because forecasting and segmentation need different things, and anonymised markdowns that only start in late 2011.

What improved the results was better features like IsPreChristmas, encodings computed only on training data, blending the model with last year's sales, and choosing five segments for usefulness rather than just the highest silhouette score, because two segments only separated small stores from everyone else.

One honest result: cleaning anomalies did not improve the boosting model, because its loss function already ignores outliers. But the cleaning was still important for segmentation, the store profiles and the safety stock.

---

## 8. Learnings and improvements (1.5 min)

**[Show: Overview tab again]**

My biggest learning is that in a multi-part problem, every piece feeds the next one. The anomaly analysis shaped the features, the segments shaped the strategy, and the forecast errors decided the safety stock.

The most valuable insight for a retailer: the real peak is the week *before* Christmas, not the week the data calls Christmas, and markdowns pay off in some stores but are wasted in others.

In the future, I would like to add receipt-level transaction data for true market baskets and personalised recommendations, hierarchical forecasting so store, department and chain totals always agree, forecast ranges instead of single numbers to set safety stock directly, and planned markdowns as inputs to the forecast.

Everything is on GitHub, and the dashboard is live on Streamlit. Thank you for watching.

---

## Quick answers if they ask follow-up questions

**How would you improve forecasting accuracy?** Add known future inputs like planned markdowns and events, build separate holiday models, use forecast ranges, tune with time-series cross-validation, and blend different models, which already helped in my project.

**Why anomaly detection before forecasting?** So the model doesn't learn one-off spikes or stock-outs as patterns, and so we keep the real holiday demand instead of deleting it.

**How do external factors affect retail?** In this data, temperature (peak around 74°F) and unemployment (minus 2.8% per point) matter; fuel price and CPI didn't once season and store were controlled.

**How would you validate segmentation?** Silhouette, Davies-Bouldin, separation ratio, stability under resampling, agreement with another algorithm, and most importantly whether the segments behave differently in ways the business can act on.

**How does this help a retailer decide better?** Forecasts drive ordering, segments decide where markdown money goes, association rules guide bundles and layout, and the anomaly monitor catches stock-outs early.
