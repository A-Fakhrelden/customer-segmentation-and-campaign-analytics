# Online Retail - Customer Segmentation (RFM + K-Means) and Dash dashboard

## Files
| File | Purpose |
|---|---|
| `retail_analysis_segmentation.ipynb` | EDA (descriptive stats, distributions, correlations, group-bys), feature engineering, encoding + scaling, RFM + K-Means, 8 insights |
| `pipeline.py` | Shared logic (features, scaling, clustering, segment naming, insights). Used by the notebook AND the dashboard |
| `app.py` | Plotly Dash dashboard |
| `requirements.txt` | Dependencies |

## Run
1. Run `online_retail_cleaning_final.ipynb` first. It writes `online_retail_clean.csv` and `customer_summary.csv`.
2. Put those two CSVs in this folder (or set `DATA_DIR` in the notebook / `RETAIL_DATA_DIR` for the app).
3. `pip install -r requirements.txt`
4. Notebook: open `retail_analysis_segmentation.ipynb` and Run All (also writes `customer_segments.csv`, `segment_profile.csv`, `insights.md`).
5. Dashboard: `python app.py`, then open http://localhost:8050 (start-up takes a few seconds while segments are computed).

## Definitions
- Gross sales = sum of `TotalPrice` on sales lines. Net revenue = including returns (negative). Dashboard "Total revenue" is net.
- Orders = distinct non-return invoices. Average order value = gross sales / orders.
- Recency = days since last purchase (snapshot = day after last date in data). Frequency = distinct invoices. Monetary = gross spend.
- K-Means runs on log1p + StandardScaler of R, F, M. k = best silhouette in 3..6 (k=2 is not actionable).
- Segment names are assigned by rule from the cluster centroids (Champions, Loyal, At Risk, New / Promising, Needs Attention, Lost / Hibernating).
- Dashboard filters (segment, country, date range) restrict transactions; segment membership and per-customer RFM are fixed from the full dataset.
