
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import subprocess
import sys

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("📊 Customer Segmentation Dashboard")
st.markdown("### Marketing Campaign Analysis using K-Means Clustering")

# File paths
FILE_PATH = "outputs/segmented_customers.csv"
MODEL_PATH = "customer_segmentation.py"

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Automatically generate segmented dataset if missing
if not os.path.exists(FILE_PATH):

    st.info("Running customer segmentation model...")

    if not os.path.exists("Dataset/marketing_campaign.csv"):
        st.error("Original marketing dataset not found in Dataset folder.")
        st.stop()

    if not os.path.exists(MODEL_PATH):
        st.error("customer_segmentation.py not found in project folder.")
        st.stop()

    result = subprocess.run(
        [sys.executable, MODEL_PATH],
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        st.error("Customer segmentation model failed.")
        st.code(result.stderr)
        st.stop()

    st.success("Customer segmentation completed!")

# Load data
df = pd.read_csv(FILE_PATH)

# Sidebar filters
st.sidebar.title("Dashboard Filters")

clusters = sorted(df["Cluster"].dropna().unique())

selected_clusters = st.sidebar.multiselect(
    "Select Customer Clusters",
    clusters,
    default=clusters
)

filtered_df = df[df["Cluster"].isin(selected_clusters)]

if filtered_df.empty:
    st.warning("Please select at least one customer cluster.")
    st.stop()

# Business overview
st.subheader("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(filtered_df))

col2.metric(
    "Average Income",
    f"₹{filtered_df['Income'].mean():,.0f}"
)

col3.metric(
    "Average Spending",
    f"₹{filtered_df['Total_Spending'].mean():,.0f}"
)

col4.metric(
    "Number of Clusters",
    filtered_df["Cluster"].nunique()
)

st.divider()

# Customer distribution
st.subheader("1. Customer Distribution")

cluster_counts = (
    filtered_df["Cluster"]
    .value_counts()
    .sort_index()
    .reset_index()
)

cluster_counts.columns = ["Cluster", "Customers"]

fig1 = px.bar(
    cluster_counts,
    x="Cluster",
    y="Customers",
    color="Cluster",
    title="Customers in Each Segment",
    text="Customers"
)

st.plotly_chart(fig1, use_container_width=True)

# Income vs spending
st.subheader("2. Income vs Spending Analysis")

fig2 = px.scatter(
    filtered_df,
    x="Income",
    y="Total_Spending",
    color="Cluster",
    hover_data=["ID", "Age"],
    title="Customer Income vs Total Spending"
)

st.plotly_chart(fig2, use_container_width=True)

# Age distribution
st.subheader("3. Customer Age Distribution")

fig3 = px.histogram(
    filtered_df,
    x="Age",
    color="Cluster",
    nbins=25,
    title="Age Distribution by Customer Segment"
)

st.plotly_chart(fig3, use_container_width=True)

# Purchase behaviour
st.subheader("4. Purchase Behaviour")

purchase_columns = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

purchase_summary = (
    filtered_df.groupby("Cluster")[purchase_columns]
    .mean()
    .reset_index()
    .melt(
        id_vars="Cluster",
        var_name="Purchase_Type",
        value_name="Average_Purchases"
    )
)

fig4 = px.bar(
    purchase_summary,
    x="Purchase_Type",
    y="Average_Purchases",
    color="Cluster",
    barmode="group",
    title="Average Purchases by Channel"
)

st.plotly_chart(fig4, use_container_width=True)

# Cluster summary
st.subheader("5. Customer Segment Summary")

summary = filtered_df.groupby("Cluster").agg(
    Customer_Count=("ID", "count"),
    Average_Income=("Income", "mean"),
    Average_Age=("Age", "mean"),
    Average_Spending=("Total_Spending", "mean")
).round(2)

st.dataframe(summary, use_container_width=True)

# Customer records
st.subheader("6. Customer Records")

st.dataframe(filtered_df, use_container_width=True)

# Download results
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇️ Download Segmented Customer Data",
    data=csv,
    file_name="segmented_customers.csv",
    mime="text/csv"
)

st.success("Customer Segmentation Dashboard Loaded Successfully!")
