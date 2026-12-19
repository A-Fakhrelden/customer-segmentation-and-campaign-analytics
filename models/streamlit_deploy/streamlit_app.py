"""
Customer Segmentation App (Streamlit)

Predicts the customer segment (Champions, At Risk, New & Developing, Lost / One-time)
from Recency, Frequency and Monetary, using the K-Means model trained in the notebook.

Run locally:  streamlit run streamlit_app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
SEGMENTS = ["Champions", "At Risk", "New & Developing", "Lost / One-time"]
COLORS = {"Champions": "#1f77b4", "At Risk": "#ff7f0e", "New & Developing": "#2ca02c", "Lost / One-time": "#7f7f7f"}


# ----------------------------------------------------------------------------
# Model (just numbers: scaler mean/std and cluster centres)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return json.loads((BASE / "model" / "segmentation_model.json").read_text())


@st.cache_data
def load_reference():
    return pd.read_csv(BASE / "model" / "customers_reference.csv")


def predict(data, model):
    """Return the segment and the distance to every segment for each row of data (Recency, Frequency, Monetary)."""
    z = (np.log1p(data[model["features"]].values.astype(float)) - model["scaler_mean"]) / model["scaler_scale"]
    centers = np.array(model["centers"])
    dist = np.sqrt(((z[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))        # rows x clusters
    names = [model["segment_names"][str(i)] for i in range(len(centers))]
    result = pd.DataFrame(dist, columns=names, index=data.index)
    return result.idxmin(axis=1).rename("Segment"), result


def closeness(distances):
    """Turn distances into a 0-100% 'closeness' score (closer segment = higher)."""
    inv = 1 / (distances + 1e-9)
    return 100 * inv / inv.sum()


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
def tab_single(model, ref):
    st.subheader("Predict the segment of one customer")
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, max_value=1000, value=30, step=1)
    frequency = c2.number_input("Frequency (number of orders)", min_value=1, max_value=500, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend, £)", min_value=1.0, max_value=1_000_000.0, value=1500.0, step=100.0)

    row = pd.DataFrame({"Recency": [recency], "Frequency": [frequency], "Monetary": [monetary]})
    segment, dist = predict(row, model)
    segment = segment.iloc[0]

    left, right = st.columns([1, 1.4])
    with left:
        st.metric("Predicted segment", segment)
        st.info(model["campaigns"][segment])

        close = closeness(dist.iloc[0]).reindex(SEGMENTS).round(1)
        fig = px.bar(x=close.values, y=close.index, orientation="h", color=close.index, color_discrete_map=COLORS,
                     labels={"x": "Closeness (%)", "y": ""})
        fig.update_layout(showlegend=False, height=230, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")

        profile = pd.DataFrame(model["profile"]).set_index("Segment").loc[segment]
        st.caption(f"Typical {segment} customer: last order {profile['Recency']:.0f} days ago, "
                   f"{profile['Frequency']:.0f} orders, £{profile['Monetary']:,.0f} spent (medians).")

    with right:
        sample = ref.sample(min(3000, len(ref)), random_state=1)
        fig = px.scatter(sample, x="Frequency", y="Monetary", color="Segment", color_discrete_map=COLORS,
                         category_orders={"Segment": SEGMENTS}, opacity=0.5, log_x=True, log_y=True)
        fig.add_scatter(x=[frequency], y=[monetary], mode="markers", name="This customer",
                        marker=dict(size=18, color="red", symbol="star", line=dict(width=1, color="black")))
        fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), legend_title_text="")
        st.plotly_chart(fig, width="stretch")


def tab_batch(model):
    st.subheader("Segment many customers from a CSV")
    st.write("Upload a CSV with the columns **Recency**, **Frequency** and **Monetary** (any other column, such as CustomerID, is kept).")

    template = pd.DataFrame({"CustomerID": [1001, 1002, 1003], "Recency": [12, 210, 45], "Frequency": [18, 4, 1], "Monetary": [9500, 1400, 230]})
    st.download_button("Download a template", template.to_csv(index=False), "template.csv", "text/csv")

    file = st.file_uploader("CSV file", type="csv")
    if file is None:
        return
    data = pd.read_csv(file)

    missing = [c for c in model["features"] if c not in data.columns]
    if missing:
        st.error(f"Missing column(s): {', '.join(missing)}")
        return

    numbers = data[model["features"]].apply(pd.to_numeric, errors="coerce")
    valid = numbers.notna().all(axis=1) & (numbers >= 0).all(axis=1)
    if (~valid).any():
        st.warning(f"{(~valid).sum()} row(s) with missing, text or negative values were skipped.")
    data = data[valid].copy()
    data[model["features"]] = numbers[valid]
    if data.empty:
        return

    data["Segment"], _ = predict(data, model)
    data["Recommended campaign"] = data["Segment"].map(model["campaigns"])

    counts = data["Segment"].value_counts().reindex(SEGMENTS).dropna().reset_index()
    counts.columns = ["Segment", "Customers"]
    c1, c2 = st.columns([1, 1.6])
    c1.dataframe(counts, hide_index=True, width="stretch")
    fig = px.bar(counts, x="Segment", y="Customers", color="Segment", color_discrete_map=COLORS)
    fig.update_layout(showlegend=False, height=280, margin=dict(l=0, r=0, t=10, b=0))
    c2.plotly_chart(fig, width="stretch")

    st.dataframe(data, width="stretch", hide_index=True)
    st.download_button("Download results", data.to_csv(index=False), "customers_with_segments.csv", "text/csv")


def tab_about(model):
    st.subheader("About the model")
    m = model["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Silhouette", f"{m['Silhouette']:.2f}", help="Higher is better, range -1 to 1")
    c2.metric("Davies-Bouldin", f"{m['Davies-Bouldin']:.2f}", help="Lower is better")
    c3.metric("Stability (ARI)", f"{m['Stability']:.2f}", help="1 = the same groups when the model is refit on a sample")

    st.markdown("**Segment profile (medians)**")
    prof = pd.DataFrame(model["profile"]).set_index("Segment").loc[SEGMENTS]
    prof = prof[["Customers", "Recency", "Frequency", "Monetary"]].round(0)
    prof["Campaign"] = [model["campaigns"][s] for s in prof.index]
    st.dataframe(prof, width="stretch")

    st.markdown("""
**How it works**
1. Recency, Frequency and Monetary are transformed with `log1p` and standardised with the saved mean and std.
2. K-Means (k = 4) was trained on 5,846 customers of the Online Retail II dataset (Dec 2009 to Dec 2011).
3. A new customer is assigned to the nearest cluster centre.

**Good to know**
- Recency was measured from the day after the last invoice in the data (10 Dec 2011). For your own data, measure it from your own reference date.
- The segments are groups on a continuous scale, not sharp categories, so customers near a border can fit two segments (see the closeness chart).
- The model reflects one UK gift retailer. Retrain it before using it on a very different business.
""")


def main():
    st.set_page_config(page_title="Customer Segmentation", page_icon="📊", layout="wide")
    st.title("📊 Customer Segmentation")
    st.caption("RFM + K-Means (k = 4) on the Online Retail II dataset")

    model, ref = load_model(), load_reference()
    t1, t2, t3 = st.tabs(["Predict one customer", "Segment a CSV", "About the model"])
    with t1:
        tab_single(model, ref)
    with t2:
        tab_batch(model)
    with t3:
        tab_about(model)


if __name__ == "__main__":
    main()
