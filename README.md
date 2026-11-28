# Integrated Retail Analytics for Store Optimization and Demand Forecasting

Capstone project. It covers anomaly detection, time-series analysis, store and department segmentation, market-basket rules, demand forecasting, external-factor analysis and strategy, all on weekly sales from 45 retail stores (Feb 2010 – Oct 2012).

**Live dashboard:** https://retail-analytics-demand-forecasting.streamlit.app/

## Results at a glance
| area | result |
|---|---|
| Anomaly detection | robust MAD detector: **F1 0.94** on planted anomalies (naive z-score 0.72) |
| Seasonality | STL seasonal strength **0.99**; pre-Christmas week **+51%**, Thanksgiving **+43%** |
| Store segments | 5 segments, silhouette 0.24, separation ratio 2.0, bootstrap ARI 0.66 |
| Market basket | 149 strong department rules, lift up to **3.7** |
| Forecasting | 1-week model **WAPE 8.1%**; 26-week chain total within **2.0% MAPE** |
| External factors | temperature (peak ≈ 74°F) and unemployment (−2.8% per pp) are significant |

The full write-up is in [REPORT.md](REPORT.md), and the talking points for the presentation video are in [VIDEO_NOTES.md](VIDEO_NOTES.md).

## Interactive dashboard (Streamlit)
`app/streamlit_app.py` has 8 tabs: overview, anomalies (pick any store and department), seasonality, store segments, market basket rules, forecast explorer (chain, store or store-department), external factors and strategy. It reads the files the notebook saves in `reports/`, so it starts in seconds.

Run it locally:
```bash
streamlit run app/streamlit_app.py
```

To deploy on Streamlit Community Cloud: push this repo to GitHub, go to share.streamlit.io, click **Create app**, pick the repo and branch `main`, and set the main file to `app/streamlit_app.py`. The app installs its packages from `app/requirements.txt`.

## Project structure
```
data/                     sales.csv, features.csv, stores.csv
notebooks/
  retail_analytics.ipynb  main notebook (executed, with outputs)
  retail_analytics.py     same notebook as plain Python (percent format)
  build_notebook.py       rebuilds the .ipynb from the .py
src/retail_utils.py       loader, features, anomaly detector, metrics
app/streamlit_app.py      interactive dashboard (+ app/requirements.txt)
reports/
  figures/                all charts (PNG)
  results.json            key numbers
  app_data/               compact data files for the dashboard
  store_segments.csv, dept_clusters.csv, association_rules_top50.csv, forecast_results.csv
REPORT.md                 full report
VIDEO_NOTES.md            presentation script + interview answers
```

## How to run (VS Code)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Open `notebooks/retail_analytics.ipynb` in VS Code, pick the `.venv` kernel and click **Run All**. It takes about 8 minutes on a laptop.

To run it from the terminal instead:
```bash
cd notebooks && jupyter nbconvert --to notebook --execute --inplace retail_analytics.ipynb
```

## Methods
- **Anomaly detection:** robust rolling-median MAD z-score per store-dept series, checked by synthetic injection (precision, recall, F1); Isolation Forest on store-weeks.
- **Time series:** STL decomposition, ACF, ADF test, holiday lift analysis.
- **Segmentation:** KMeans (k chosen with silhouette, Davies-Bouldin and Calinski-Harabasz), checked against Ward clustering and with bootstrap ARI; departments clustered by seasonal shape.
- **Market basket:** store-week "baskets" of departments that sell above their usual share, mined with FP-Growth and ranked by lift.
- **Forecasting:** seasonal naive, store-dept mean, HistGradientBoosting (short- and long-horizon), blend, Holt-Winters; 2 rolling-origin folds of 26 weeks; WMAE, MAE, RMSE, WAPE.
- **External factors:** panel OLS with store and week fixed effects and clustered SE, ablation, permutation importance.
