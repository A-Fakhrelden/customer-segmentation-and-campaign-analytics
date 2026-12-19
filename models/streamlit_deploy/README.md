# Customer Segmentation App (Streamlit)

Predicts a customer's segment (Champions, At Risk, New & Developing, Lost / One-time) from Recency, Frequency and Monetary.
Model: K-Means (k = 4) on RFM, trained on the Online Retail II dataset. Details are in `customer_segmentation_simple.ipynb`.

## Run locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploy on Streamlit Community Cloud (free)
1. Push this folder to a GitHub repository (`streamlit_app.py`, `requirements.txt`, `model/`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Create app, pick the repository and branch, set the main file to `streamlit_app.py`, click Deploy.

## Files
- `streamlit_app.py`: the app (predict one customer, segment a CSV, model info)
- `model/segmentation_model.json`: scaler mean/std, cluster centres, segment names, campaigns, metrics
- `model/customers_reference.csv`: RFM and segment of the training customers (used for the scatter plot)
