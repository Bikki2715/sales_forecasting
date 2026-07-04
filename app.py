"""
Sales Forecasting & Demand Intelligence Dashboard
Streamlit app for Task 7 of the internship project.

Run locally with:  streamlit run app.py
Deploy on Streamlit Community Cloud by pushing this repo to GitHub and
connecting it at https://share.streamlit.io
"""

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")

# ---------------------------------------------------------------------------
# Data loading (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True, errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True, errors="coerce")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["YearMonth"] = df["Order Date"].dt.to_period("M")
    return df

df = load_data()

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

# ===========================================================================
# PAGE 1 — SALES OVERVIEW DASHBOARD
# ===========================================================================
if page == "Sales Overview":
    st.title("📈 Sales Overview Dashboard")

    # --- Total sales by year (bar chart) ---
    st.subheader("Total Sales by Year")
    yearly_sales = df.groupby("Year")["Sales"].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(yearly_sales.index.astype(str), yearly_sales.values, color="steelblue")
    ax.set_xlabel("Year")
    ax.set_ylabel("Total Sales")
    st.pyplot(fig)

    # --- Monthly sales trend (line chart) ---
    st.subheader("Monthly Sales Trend")
    monthly_sales = df.groupby("YearMonth")["Sales"].sum()
    monthly_sales.index = monthly_sales.index.to_timestamp()
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(monthly_sales.index, monthly_sales.values, color="darkorange")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Sales")
    st.pyplot(fig2)

    # --- Sales by region and category with interactive filters ---
    st.subheader("Sales by Region and Category")
    col1, col2 = st.columns(2)
    with col1:
        selected_region = st.multiselect(
            "Filter by Region", options=df["Region"].unique(), default=list(df["Region"].unique())
        )
    with col2:
        selected_category = st.multiselect(
            "Filter by Category", options=df["Category"].unique(), default=list(df["Category"].unique())
        )

    filtered = df[df["Region"].isin(selected_region) & df["Category"].isin(selected_category)]
    grouped = filtered.groupby(["Region", "Category"])["Sales"].sum().reset_index()

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    sns.barplot(data=grouped, x="Region", y="Sales", hue="Category", ax=ax3)
    st.pyplot(fig3)

# ===========================================================================
# PAGE 2 — FORECAST EXPLORER
# ===========================================================================
elif page == "Forecast Explorer":
    st.title("🔮 Forecast Explorer")
    st.write("Forecasts are generated using **Prophet**, the best-performing model from Task 3.")

    col1, col2 = st.columns(2)
    with col1:
        filter_type = st.selectbox("Select filter type", ["Category", "Region"])
    with col2:
        if filter_type == "Category":
            options = df["Category"].unique()
        else:
            options = df["Region"].unique()
        filter_value = st.selectbox(f"Select {filter_type}", options)

    horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    @st.cache_data
    def run_prophet_forecast(filter_type, filter_value, periods):
        segment_df = df[df[filter_type] == filter_value]
        monthly = segment_df.groupby(segment_df["Order Date"].dt.to_period("M"))["Sales"].sum().reset_index()
        monthly["Order Date"] = monthly["Order Date"].dt.to_timestamp()
        monthly.columns = ["ds", "y"]

        # hold out last 3 months to compute MAE/RMSE
        train = monthly.iloc[:-3]
        test = monthly.iloc[-3:]

        model = Prophet(yearly_seasonality=True, weekly_seasonality=False)
        model.fit(train)

        future = model.make_future_dataframe(periods=max(periods, 3), freq="MS")
        forecast = model.predict(future)

        # metrics computed on the held-out 3 months
        pred_for_test = forecast.set_index("ds").loc[test["ds"], "yhat"]
        mae = mean_absolute_error(test["y"], pred_for_test)
        rmse = np.sqrt(mean_squared_error(test["y"], pred_for_test))

        return monthly, forecast, mae, rmse

    monthly, forecast, mae, rmse = run_prophet_forecast(filter_type, filter_value, horizon)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["ds"], monthly["y"], label="Actual", color="steelblue")
    forecast_tail = forecast.tail(horizon)
    ax.plot(forecast_tail["ds"], forecast_tail["yhat"], label="Forecast", color="red", marker="o")
    ax.fill_between(
        forecast_tail["ds"], forecast_tail["yhat_lower"], forecast_tail["yhat_upper"],
        color="pink", alpha=0.3, label="Confidence Interval"
    )
    ax.legend()
    ax.set_title(f"{horizon}-Month Forecast for {filter_value}")
    st.pyplot(fig)

    st.subheader("Model Accuracy (on held-out test months)")
    c1, c2 = st.columns(2)
    c1.metric("MAE", f"{mae:,.2f}")
    c2.metric("RMSE", f"{rmse:,.2f}")

# ===========================================================================
# PAGE 3 — ANOMALY REPORT
# ===========================================================================
elif page == "Anomaly Report":
    st.title("🚨 Anomaly Report")

    @st.cache_data
    def compute_anomalies():
        weekly = df.groupby(df["Order Date"].dt.to_period("W"))["Sales"].sum().reset_index()
        weekly.columns = ["Week", "Sales"]
        weekly["Week"] = weekly["Week"].dt.to_timestamp()

        iso = IsolationForest(contamination=0.05, random_state=42)
        weekly["iso_anomaly"] = iso.fit_predict(weekly[["Sales"]])
        weekly["iso_anomaly"] = weekly["iso_anomaly"].map({1: 0, -1: 1})

        weekly["rolling_mean"] = weekly["Sales"].shift(1).rolling(4).mean()
        weekly["rolling_std"] = weekly["Sales"].shift(1).rolling(4).std()
        weekly["z_score"] = (weekly["Sales"] - weekly["rolling_mean"]) / weekly["rolling_std"]
        weekly["z_anomaly"] = (weekly["z_score"].abs() > 2).astype(int)
        return weekly

    weekly = compute_anomalies()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly["Week"], weekly["Sales"], label="Weekly Sales", color="steelblue")
    iso_anom = weekly[weekly["iso_anomaly"] == 1]
    ax.scatter(iso_anom["Week"], iso_anom["Sales"], color="red", label="Isolation Forest Anomaly", zorder=5)
    ax.legend()
    ax.set_title("Weekly Sales with Detected Anomalies")
    st.pyplot(fig)

    st.subheader("Detected Anomalies (Isolation Forest)")
    st.dataframe(iso_anom[["Week", "Sales"]].reset_index(drop=True))

    st.subheader("Detected Anomalies (Z-Score)")
    z_anom = weekly[weekly["z_anomaly"] == 1]
    st.dataframe(z_anom[["Week", "Sales", "z_score"]].reset_index(drop=True))

# ===========================================================================
# PAGE 4 — PRODUCT DEMAND SEGMENTS
# ===========================================================================
elif page == "Product Demand Segments":
    st.title("🧩 Product Demand Segments")

    @st.cache_data
    def compute_clusters():
        total_sales = df.groupby("Sub-Category")["Sales"].sum()
        avg_order_value = df.groupby("Sub-Category")["Sales"].mean()
        monthly_subcat = df.groupby(["Sub-Category", "YearMonth"])["Sales"].sum().reset_index()
        volatility = monthly_subcat.groupby("Sub-Category")["Sales"].std()

        yearly_subcat = df.groupby(["Sub-Category", "Year"])["Sales"].sum().reset_index()
        first_year, last_year = yearly_subcat["Year"].min(), yearly_subcat["Year"].max()
        first = yearly_subcat[yearly_subcat["Year"] == first_year].set_index("Sub-Category")["Sales"]
        last = yearly_subcat[yearly_subcat["Year"] == last_year].set_index("Sub-Category")["Sales"]
        growth_rate = ((last - first) / first) * 100

        features = pd.DataFrame({
            "Total_Sales": total_sales,
            "Growth_Rate_%": growth_rate,
            "Volatility": volatility,
            "Avg_Order_Value": avg_order_value,
        }).dropna()

        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)

        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        features["Cluster"] = kmeans.fit_predict(scaled)

        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(scaled)
        features["PCA1"] = pca_result[:, 0]
        features["PCA2"] = pca_result[:, 1]

        return features

    features = compute_clusters()

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=features, x="PCA1", y="PCA2", hue="Cluster", palette="Set2", s=120, ax=ax)
    for i, subcat in enumerate(features.index):
        ax.annotate(subcat, (features["PCA1"].iloc[i], features["PCA2"].iloc[i]), fontsize=8)
    ax.set_title("Product Sub-Category Clusters (PCA Projection)")
    st.pyplot(fig)

    st.subheader("Sub-Categories by Cluster")
    st.dataframe(
        features[["Total_Sales", "Growth_Rate_%", "Volatility", "Avg_Order_Value", "Cluster"]]
        .sort_values("Cluster")
    )
