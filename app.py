"""Streamlit dashboard for the customer segmentation pipeline."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Dataset" / "marketing_campaign.csv"
MODEL_PATH = BASE_DIR / "customer_segmentation.py"
OUTPUT_PATH = BASE_DIR / "outputs" / "segmented_customers.csv"
REQUIRED_OUTPUT_COLUMNS = {
    "ID", "Income", "Age", "Total_Spending", "Cluster",
    "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
}
LOGGER = logging.getLogger(__name__)


def ensure_analysis_exists() -> None:
    """Run the analysis if its output is missing, with bounded execution time."""
    if OUTPUT_PATH.is_file():
        return
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset file was not found: {DATASET_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Analysis script was not found: {MODEL_PATH}")

    try:
        completed = subprocess.run(
            [sys.executable, str(MODEL_PATH)],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Analysis exceeded the 5-minute time limit.") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start the analysis process: {exc}") from exc

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "No diagnostic output.").strip()
        raise RuntimeError(f"Analysis process failed (exit {completed.returncode}).\n{detail}")
    if not OUTPUT_PATH.is_file():
        raise RuntimeError("Analysis finished but did not create the expected CSV output.")


@st.cache_data(show_spinner=False)
def load_segmented_data(path: str, modified_time: float) -> pd.DataFrame:
    """Load and validate the generated segmentation output."""
    del modified_time  # Included in the cache key so changed files are reloaded.
    frame = pd.read_csv(path)
    missing = sorted(REQUIRED_OUTPUT_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Generated CSV is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Generated CSV contains no customer records.")
    return frame


def main() -> None:
    st.set_page_config(
        page_title="Customer Segmentation Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 Customer Segmentation Dashboard")
    st.markdown("### Marketing Campaign Analysis using K-Means Clustering")

    with st.spinner("Checking customer segmentation results..."):
        try:
            ensure_analysis_exists()
            data = load_segmented_data(str(OUTPUT_PATH), OUTPUT_PATH.stat().st_mtime)
        except (
            FileNotFoundError,
            PermissionError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
            RuntimeError,
            OSError,
        ) as exc:
            LOGGER.exception("Unable to load dashboard data")
            st.error("The dashboard could not load valid analysis results.")
            st.code(str(exc))
            st.info(
                "Check that Dataset/marketing_campaign.csv exists, then run "
                "'python customer_segmentation.py' from the project folder."
            )
            st.stop()

    st.sidebar.title("Dashboard Filters")
    clusters = sorted(data["Cluster"].dropna().unique().tolist())
    selected_clusters = st.sidebar.multiselect(
        "Select Customer Clusters", clusters, default=clusters
    )
    filtered = data[data["Cluster"].isin(selected_clusters)]

    if filtered.empty:
        st.warning("No customers match the selected clusters. Select at least one cluster.")
        st.stop()

    st.subheader("Business Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(filtered):,}")
    col2.metric("Average Income", f"₹{filtered['Income'].mean():,.0f}")
    col3.metric("Average Spending", f"₹{filtered['Total_Spending'].mean():,.0f}")
    col4.metric("Number of Clusters", filtered["Cluster"].nunique())
    st.divider()

    st.subheader("1. Customer Distribution")
    cluster_counts = (
        filtered["Cluster"].value_counts().sort_index().rename_axis("Cluster")
        .reset_index(name="Customers")
    )
    fig1 = px.bar(
        cluster_counts, x="Cluster", y="Customers", color="Cluster",
        title="Customers in Each Segment", text="Customers",
    )
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("2. Income vs Spending Analysis")
    fig2 = px.scatter(
        filtered, x="Income", y="Total_Spending", color="Cluster",
        hover_data=["ID", "Age"], title="Customer Income vs Total Spending",
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("3. Customer Age Distribution")
    fig3 = px.histogram(
        filtered, x="Age", color="Cluster", nbins=25,
        title="Age Distribution by Customer Segment",
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("4. Purchase Behaviour")
    purchase_columns = [
        "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"
    ]
    purchase_summary = (
        filtered.groupby("Cluster")[purchase_columns].mean().reset_index()
        .melt(
            id_vars="Cluster",
            var_name="Purchase_Type",
            value_name="Average_Purchases",
        )
    )
    fig4 = px.bar(
        purchase_summary, x="Purchase_Type", y="Average_Purchases",
        color="Cluster", barmode="group",
        title="Average Purchases by Channel",
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("5. Customer Segment Summary")
    summary = filtered.groupby("Cluster").agg(
        Customer_Count=("ID", "count"),
        Average_Income=("Income", "mean"),
        Average_Age=("Age", "mean"),
        Average_Spending=("Total_Spending", "mean"),
    ).round(2)
    st.dataframe(summary, use_container_width=True)

    st.subheader("6. Customer Records")
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        label="⬇️ Download Segmented Customer Data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="segmented_customers.csv",
        mime="text/csv",
    )
    st.success("Customer Segmentation Dashboard Loaded Successfully!")


if __name__ == "__main__":
    main()
