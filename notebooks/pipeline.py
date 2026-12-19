"""
Shared analysis pipeline for the Online Retail customer-segmentation project.

Used by BOTH the analysis notebook and the Dash dashboard so that numbers
shown in the report and on the dashboard always come from the same code.

Inputs (produced by online_retail_cleaning_final.ipynb):
    online_retail_clean.csv   - cleaned transaction lines
    customer_summary.csv      - customer-level summary incl. DiscountAmount
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------
def _clean_id(s: pd.Series) -> pd.Series:
    """'13085.0' -> '13085' (the cleaning notebook leaves a trailing .0)."""
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def load_data(data_dir: str | os.PathLike = ".") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the two CSVs written by the cleaning notebook."""
    data_dir = Path(data_dir)
    df = pd.read_csv(
        data_dir / "online_retail_clean.csv",
        encoding="utf-8-sig",
        dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
        parse_dates=["InvoiceDate"],
    )
    df["CustomerID"] = _clean_id(df["CustomerID"])
    df["Is_Return"] = df["Is_Return"].astype(bool)
    df["Month"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    cs_path = data_dir / "customer_summary.csv"
    if cs_path.exists():
        cs = pd.read_csv(cs_path, encoding="utf-8-sig")
        cs = cs.rename(columns={cs.columns[0]: "CustomerID"})
        cs["CustomerID"] = _clean_id(cs["CustomerID"])
        cs = cs.set_index("CustomerID")
    else:
        cs = pd.DataFrame(index=pd.Index(df["CustomerID"].unique(), name="CustomerID"))
    return df, cs


# --------------------------------------------------------------------------
# 2. Feature engineering (customer level)
# --------------------------------------------------------------------------
def build_features(df: pd.DataFrame, cs: pd.DataFrame) -> pd.DataFrame:
    """One row per customer. RFM + extra behavioural features.

    Recency / Frequency / Monetary are computed from SALES lines only
    (returns are handled separately through ReturnRate / NetRevenue).
    """
    sales = df.loc[~df["Is_Return"] & (df["Quantity"] > 0)]
    returns = df.loc[df["Is_Return"] & (df["Quantity"] < 0)]
    snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

    g = sales.groupby("CustomerID")
    inv = sales.groupby(["CustomerID", "InvoiceNo"]).agg(
        order_value=("TotalPrice", "sum"),
        order_qty=("Quantity", "sum"),
        order_date=("InvoiceDate", "min"),
    )
    gi = inv.groupby("CustomerID")

    f = pd.DataFrame(
        {
            "Recency": (snapshot - g["InvoiceDate"].max()).dt.days,
            "Frequency": gi.size(),
            "Monetary": g["TotalPrice"].sum(),
            "AvgOrderValue": gi["order_value"].mean(),
            "AvgItemsPerOrder": gi["order_qty"].mean(),
            "UniqueProducts": g["StockCode"].nunique(),
            "FirstPurchase": g["InvoiceDate"].min(),
            "LastPurchase": g["InvoiceDate"].max(),
        }
    )
    f["TenureDays"] = (f["LastPurchase"] - f["FirstPurchase"]).dt.days
    f["AvgDaysBetweenOrders"] = np.where(
        f["Frequency"] > 1, f["TenureDays"] / (f["Frequency"] - 1).clip(lower=1), 0.0
    )

    ret_qty = (-returns.groupby("CustomerID")["Quantity"].sum()).reindex(f.index).fillna(0)
    ret_val = (-returns.groupby("CustomerID")["TotalPrice"].sum()).reindex(f.index).fillna(0)
    buy_qty = g["Quantity"].sum()
    f["ReturnedQty"] = ret_qty
    f["ReturnRate"] = (ret_qty / buy_qty).clip(0, 1)
    f["NetRevenue"] = f["Monetary"] - ret_val

    # Country = the country the customer ordered from most often
    f["Country"] = (
        sales.groupby("CustomerID")["Country"].agg(lambda s: s.value_counts().index[0]).reindex(f.index)
    )
    f["DiscountAmount"] = cs["DiscountAmount"].reindex(f.index).fillna(0.0) if "DiscountAmount" in cs else 0.0
    f["IsUK"] = (f["Country"] == "UNITED KINGDOM").astype(int)
    return f


# --------------------------------------------------------------------------
# 3. Encoding + scaling
# --------------------------------------------------------------------------
SKEWED = [
    "Recency", "Frequency", "Monetary", "AvgOrderValue", "AvgItemsPerOrder",
    "UniqueProducts", "TenureDays", "AvgDaysBetweenOrders", "DiscountAmount",
]
RFM = ["Recency", "Frequency", "Monetary"]


def encode_and_scale(f: pd.DataFrame, top_countries: int = 5):
    """Return (X_full, X_rfm, scaler_rfm).

    * Skewed numeric features -> log1p (RFM is heavily right-skewed)
    * Country -> grouped (top N + OTHER) then one-hot encoded, plus IsUK flag
    * Everything -> StandardScaler (mean 0, std 1) so no feature dominates K-Means
    X_rfm (log1p + StandardScaler on R,F,M) is what K-Means is trained on.
    """
    logged = f[SKEWED].apply(np.log1p)
    top = f["Country"].value_counts().head(top_countries).index
    cgroup = f["Country"].where(f["Country"].isin(top), "OTHER")
    country_ohe = pd.get_dummies(cgroup, prefix="Country", dtype=float)

    num = pd.concat([logged, f[["ReturnRate"]]], axis=1)
    num_scaled = pd.DataFrame(StandardScaler().fit_transform(num), index=f.index, columns=num.columns)
    X_full = pd.concat([num_scaled, country_ohe], axis=1)

    scaler = StandardScaler()
    X_rfm = pd.DataFrame(scaler.fit_transform(np.log1p(f[RFM])), index=f.index, columns=RFM)
    return X_full, X_rfm, scaler


# --------------------------------------------------------------------------
# 4. Clustering
# --------------------------------------------------------------------------
def evaluate_k(X: pd.DataFrame, k_range=range(2, 11), sample: int = 5000) -> pd.DataFrame:
    """Inertia (elbow) and silhouette for each k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        sil = silhouette_score(X, km.labels_, sample_size=min(sample, len(X)), random_state=RANDOM_STATE)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def pick_k(scores: pd.DataFrame, lo: int = 3, hi: int = 6) -> int:
    """Best silhouette within a business-usable range.

    k=2 often wins on silhouette alone but only gives 'good' vs 'bad'
    customers, which is not actionable - so we search 3..6.
    """
    s = scores[(scores["k"] >= lo) & (scores["k"] <= hi)]
    return int(s.loc[s["silhouette"].idxmax(), "k"])


CAMPAIGNS = {
    "Champions": "VIP programme: early access to new ranges, loyalty rewards, referral bonus. Reward, don't discount.",
    "Loyal Customers": "Cross-sell and bundle offers, loyalty tiers, volume-discount nudges to lift basket size.",
    "New / Promising": "Welcome series and a second-purchase incentive within 30 days to build the repeat habit.",
    "At Risk": "Win-back campaign: personalised 'we miss you' offer with a deadline, based on past purchases.",
    "Needs Attention": "Seasonal reminders and limited-time bundles; ask for feedback to understand the drop in activity.",
    "Lost / Hibernating": "Low-cost reactivation email; stop paid spend on them if there is no response.",
}


def campaign_for(label: str) -> str:
    return CAMPAIGNS.get(label.split(" (")[0], "")


def fit_segments(f: pd.DataFrame, X_rfm: pd.DataFrame, k: int):
    """Fit K-Means and attach readable segment names. Returns (features, model)."""
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_rfm)
    out = f.copy()
    out["Cluster"] = km.labels_

    cent = X_rfm.groupby(km.labels_).mean()  # centroids in scaled RFM space
    r = -cent["Recency"]  # high r = bought recently
    score = r + cent["Frequency"] + cent["Monetary"]
    order = score.sort_values(ascending=False).index
    top, bottom = order[0], order[-1]

    names: dict[int, str] = {}
    for c in order:
        if c == top:
            names[c] = "Champions"
        elif r[c] < 0 and (cent.loc[c, "Frequency"] + cent.loc[c, "Monetary"]) > 0:
            names[c] = "At Risk"
        elif c == bottom and r[c] <= 0:
            names[c] = "Lost / Hibernating"
        elif r[c] > 0 and cent.loc[c, "Frequency"] > 0:
            names[c] = "Loyal Customers"
        elif r[c] > 0:
            names[c] = "New / Promising"
        elif c == bottom:
            names[c] = "Lost / Hibernating"
        else:
            names[c] = "Needs Attention"
    # make names unique (best-scoring cluster keeps the plain name)
    seen: dict[str, int] = {}
    for c in order:
        n = names[c]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[c] = f"{n} ({seen[n]})"
    out["Segment"] = out["Cluster"].map(names)
    out["Segment"] = pd.Categorical(out["Segment"], categories=[names[c] for c in order], ordered=True)
    return out, km


def segment_profile(f: pd.DataFrame) -> pd.DataFrame:
    """Segment-level table: size, RFM means, value share, recommended campaign."""
    g = f.groupby("Segment", observed=True)
    p = g.agg(
        Customers=("Recency", "size"),
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
        AvgOrderValue=("AvgOrderValue", "mean"),
        ReturnRate=("ReturnRate", "mean"),
        Revenue=("NetRevenue", "sum"),
    )
    p["CustomerShare"] = p["Customers"] / p["Customers"].sum()
    p["RevenueShare"] = p["Revenue"] / p["Revenue"].sum()
    p["Campaign"] = [campaign_for(s) for s in p.index.astype(str)]
    return p


def pca_coords(X_rfm: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    pca = PCA(n_components=3, random_state=RANDOM_STATE).fit(X_rfm)
    c = pd.DataFrame(pca.transform(X_rfm), index=X_rfm.index, columns=["PC1", "PC2", "PC3"])
    return c, pca.explained_variance_ratio_


def run_pipeline(data_dir: str | os.PathLike = "."):
    """Everything the dashboard needs, in one call."""
    df, cs = load_data(data_dir)
    feats = build_features(df, cs)
    X_full, X_rfm, _ = encode_and_scale(feats)
    scores = evaluate_k(X_rfm)
    k = pick_k(scores)
    seg, km = fit_segments(feats, X_rfm, k)
    pcs, var = pca_coords(X_rfm)
    seg = seg.join(pcs)
    df = df.merge(seg[["Segment"]], left_on="CustomerID", right_index=True, how="left")
    df["Segment"] = df["Segment"].astype("category")
    return dict(df=df, customers=seg, scores=scores, k=k, pca_var=var, X_full=X_full, X_rfm=X_rfm)


# --------------------------------------------------------------------------
# 5. Insights (every number is computed from the data)
# --------------------------------------------------------------------------
def _money(x: float) -> str:
    return f"£{x:,.0f}"


def make_insights(df: pd.DataFrame, cust: pd.DataFrame) -> list[dict]:
    """Return a list of {title, number, meaning, action} dicts."""
    out: list[dict] = []
    sales = df.loc[~df["Is_Return"] & (df["Quantity"] > 0)]
    gross = sales["TotalPrice"].sum()

    # 1 - Pareto concentration
    m = cust["Monetary"].sort_values(ascending=False)
    top_n = max(1, int(round(len(m) * 0.2)))
    top_share = m.iloc[:top_n].sum() / m.sum()
    out.append(dict(
        title="Customer revenue concentration (Pareto)",
        number=f"The top 20% of customers ({top_n:,} of {len(m):,}) generate {top_share:.0%} of gross sales.",
        meaning=("Revenue is heavily dependent on a small core group; losing a few of them would be felt immediately."
                 if top_share >= 0.6 else
                 "Revenue is spread fairly evenly, so the business is not overly exposed to a handful of accounts."),
        action=("Create a VIP / account-management track for this group (early access, dedicated contact) and monitor their recency monthly."
                if top_share >= 0.6 else
                "Focus on lifting frequency across the broad base rather than guarding a few big accounts."),
    ))

    # 2 - Top segment: customers vs revenue
    prof = segment_profile(cust)
    best = prof["RevenueShare"].idxmax()
    out.append(dict(
        title=f"'{best}' is the biggest revenue driver",
        number=(f"The '{best}' segment is {prof.loc[best,'CustomerShare']:.0%} of customers but "
                f"{prof.loc[best,'RevenueShare']:.0%} of net revenue "
                f"(avg {prof.loc[best,'Frequency']:.1f} orders, last bought {prof.loc[best,'Recency']:.0f} days ago)."),
        meaning="Value per customer differs between segments, so one generic campaign wastes budget.",
        action=f"Ring-fence retention spend for '{best}': {campaign_for(str(best))}",
    ))

    # 3 - One-time buyers
    one = cust["Frequency"] == 1
    one_share = one.mean()
    one_rev = cust.loc[one, "Monetary"].sum() / cust["Monetary"].sum()
    out.append(dict(
        title="Repeat-purchase behaviour",
        number=f"{one.sum():,} customers ({one_share:.0%}) bought only once, contributing {one_rev:.0%} of gross sales.",
        meaning=("A large part of the base is not converting into repeat buyers - the first order is not creating a habit."
                 if one_share >= 0.25 else
                 "Most customers do come back, so the repeat-purchase habit is already fairly strong."),
        action="Trigger a second-purchase offer 2-4 weeks after the first order (welcome email + small incentive) and track repeat rate as a KPI.",
    ))

    # 4 - Seasonality (complete months only)
    mon = df.groupby("Month")["TotalPrice"].sum()
    if len(mon) > 2:
        mon = mon.iloc[:-1]  # last month is usually partial
    by_cal = mon.groupby(mon.index.month).mean()
    names = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    pk = by_cal.idxmax()
    mult = by_cal.max() / by_cal.mean()
    q4 = by_cal.loc[[x for x in (9, 10, 11) if x in by_cal.index]].sum() / by_cal.sum()
    out.append(dict(
        title="Seasonality in monthly revenue",
        number=f"{names[pk]} is the peak month at {mult:.1f}x the average month; Sep-Nov together bring {q4:.0%} of annual revenue.",
        meaning=("Sales are clearly seasonal, with a pronounced peak versus a typical month."
                 if mult >= 1.3 else "Revenue is fairly flat across the year; seasonality is mild."),
        action=(f"Lock in stock and supplier capacity ahead of {names[pk]}, and schedule the heaviest campaigns in the weeks before it."
                if mult >= 1.3 else "Use promotions to smooth quieter months instead of concentrating on a peak."),
    ))

    # 5 - Geography
    by_c = df.groupby("Country", observed=True)["TotalPrice"].sum().sort_values(ascending=False)
    uk = by_c.get("UNITED KINGDOM", 0.0) / by_c.sum()
    non_uk = by_c.drop("UNITED KINGDOM", errors="ignore")
    if len(non_uk):
        c1 = non_uk.index[0]
        out.append(dict(
            title="Geographic concentration",
            number=(f"The UK accounts for {uk:.0%} of net revenue; the largest export market is {str(c1).title()} "
                    f"({non_uk.iloc[0] / by_c.sum():.1%}) across {len(by_c)} countries."),
            meaning=("The business is dependent on one home market." if uk >= 0.8
                     else "Revenue is reasonably diversified across markets."),
            action=(f"Pilot localised campaigns (shipping offers, language) in {str(c1).title()} and the next 2-3 export markets before spending broadly."
                    if uk >= 0.8 else "Keep investing in the leading markets and monitor the smaller ones for growth."),
        ))

    # 6 - Returns
    ret_val = -df.loc[df["Is_Return"], "TotalPrice"].sum()
    rr_val = ret_val / gross
    worst = prof["ReturnRate"].idxmax()
    ret_items = (-df.loc[df["Is_Return"]].groupby("Description", observed=True)["Quantity"].sum()).sort_values(ascending=False)
    top_item = str(ret_items.index[0]).title() if len(ret_items) else "n/a"
    out.append(dict(
        title="Returns reduce net revenue",
        number=(f"Returns equal {rr_val:.1%} of gross sales ({_money(ret_val)}); the '{worst}' segment has the highest average "
                f"return rate ({prof.loc[worst,'ReturnRate']:.1%}). Most-returned item: {top_item} ({ret_items.iloc[0] if len(ret_items) else 0:,.0f} units)."),
        meaning=("Returns are a material leak in net revenue and point to quality or expectation problems on specific items." if rr_val >= 0.03 else "Returns are small relative to sales overall, but a few items or segments may still stand out."),
        action="Review descriptions/photos and supplier quality for the most-returned items, and add a returns-reason field to find the cause.",
    ))

    # 7 - Valuable lapsed customers
    hi_val = cust["Monetary"] >= cust["Monetary"].quantile(0.75)
    lapsed = cust["Recency"] > 90
    v = hi_val & lapsed
    out.append(dict(
        title="Valuable lapsed customers",
        number=(f"{v.sum():,} top-quartile customers haven't ordered in 90+ days; they previously spent "
                f"{_money(cust.loc[v,'Monetary'].sum())} ({cust.loc[v,'Monetary'].sum() / gross:.0%} of gross sales)."),
        meaning="These are proven high spenders who are at risk of churning permanently - cheaper to win back than to acquire new customers.",
        action="Send a personalised win-back offer (their past categories + a deadline) now, and set an automatic alert when a top-quartile customer passes 60 days without an order.",
    ))

    # 8 - Peak timing
    dow = sales.groupby("DayOfWeek")["TotalPrice"].sum()
    hr = sales.groupby("Hour")["TotalPrice"].sum()
    out.append(dict(
        title="Orders cluster at specific times",
        number=f"{dow.idxmax()} is the top revenue day ({dow.max() / dow.sum():.0%} of sales) and {int(hr.idxmax()):02d}:00 is the busiest hour ({hr.max() / hr.sum():.0%}).",
        meaning="Ordering is concentrated in predictable windows rather than spread evenly.",
        action="Schedule email campaigns and promotions to land just before the peak window, and staff/ship-out capacity around it.",
    ))
    return out


def insights_markdown(insights: list[dict]) -> str:
    lines = []
    for i, it in enumerate(insights, 1):
        lines.append(f"**Insight {i} - {it['title']}**\n\n- **Number:** {it['number']}\n- **What it means:** {it['meaning']}\n- **Suggested action:** {it['action']}\n")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    res = run_pipeline(sys.argv[1] if len(sys.argv) > 1 else ".")
    print("k =", res["k"])
    print(res["scores"].round(3))
    print(segment_profile(res["customers"]).drop(columns="Campaign").round(2))
    print(insights_markdown(make_insights(res["df"], res["customers"])))
