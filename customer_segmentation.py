"""Reusable customer segmentation pipeline for the marketing campaign dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe for headless runs and CI.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "Dataset" / "marketing_campaign.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"
RANDOM_STATE = 42
N_CLUSTERS = 4
SPENDING_COLUMNS = [
    "MntWines", "MntFruits", "MntMeatProducts",
    "MntFishProducts", "MntSweetProducts", "MntGoldProds",
]
FEATURE_COLUMNS = [
    "Income", "Age", "Recency", "NumWebPurchases",
    "NumCatalogPurchases", "NumStorePurchases", "Total_Spending",
]
REQUIRED_COLUMNS = {
    "ID", "Year_Birth", "Income", "Recency",
    "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases",
    *SPENDING_COLUMNS,
}
LOGGER = logging.getLogger("customer_segmentation")


def load_data(path: Path) -> pd.DataFrame:
    """Load the tab-separated campaign data and validate its schema."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path, sep="\t")
    frame.columns = frame.columns.str.strip()
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no records.")
    return frame


def prepare_features(frame: pd.DataFrame, reference_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean records and create the numeric feature matrix used by K-Means."""
    data = frame.drop_duplicates().copy()
    for column in [*SPENDING_COLUMNS, "Income", "Year_Birth", "Recency",
                   "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    income_median = data["Income"].median()
    if pd.isna(income_median):
        raise ValueError("Income has no valid numeric values; cannot impute missing income.")
    data["Income"] = data["Income"].fillna(income_median)
    data["Age"] = reference_year - data["Year_Birth"]
    data["Total_Spending"] = data[SPENDING_COLUMNS].fillna(0).sum(axis=1)

    features = data[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    valid = features.notna().all(axis=1)
    data = data.loc[valid].copy()
    features = features.loc[valid].copy()
    if len(features) <= N_CLUSTERS:
        raise ValueError(f"Need more than {N_CLUSTERS} valid customers; found {len(features)}.")
    if features.nunique().max() <= 1:
        raise ValueError("Selected features contain no usable variation.")
    return data, features


def run_analysis(dataset: Path = DEFAULT_DATASET, output_dir: Path = DEFAULT_OUTPUT,
                 reference_year: int = 2026) -> dict[str, object]:
    """Fit K-Means, evaluate it, and write reproducible analysis outputs."""
    data = load_data(dataset)
    data, features = prepare_features(data, reference_year)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    inertias: list[float] = []
    for k in range(2, min(10, len(data) - 1) + 1):
        candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        candidate.fit(scaled)
        inertias.append(float(candidate.inertia_))

    model = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(scaled)
    if len(np.unique(labels)) < 2:
        raise RuntimeError("K-Means produced fewer than two distinct clusters.")
    score = float(silhouette_score(scaled, labels))

    data["Cluster"] = labels
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coordinates = pca.fit_transform(scaled)
    data["PCA1"], data["PCA2"] = coordinates[:, 0], coordinates[:, 1]

    summary = data.groupby("Cluster").agg(
        Customer_Count=("ID", "count"),
        Average_Income=("Income", "mean"),
        Average_Age=("Age", "mean"),
        Average_Spending=("Total_Spending", "mean"),
        Average_Web_Purchases=("NumWebPurchases", "mean"),
    ).round(2)

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(2, len(inertias) + 2), inertias, marker="o")
    plt.title("K-Means Elbow Analysis")
    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "elbow_method.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=data, x="PCA1", y="PCA2", hue="Cluster",
                    palette="viridis", s=35, alpha=0.8)
    plt.title("Customer Segments (PCA projection)")
    plt.tight_layout()
    plt.savefig(output_dir / "customer_clusters.png", dpi=150)
    plt.close()

    data.to_csv(output_dir / "segmented_customers.csv", index=False)
    summary.to_csv(output_dir / "cluster_summary.csv")
    metrics = {
        "records_analyzed": int(len(data)),
        "clusters": int(data["Cluster"].nunique()),
        "silhouette_score": round(score, 4),
        "reference_year_for_age": reference_year,
    }
    pd.DataFrame([metrics]).to_csv(output_dir / "model_metrics.csv", index=False)
    LOGGER.info("Analysis complete: %s", metrics)
    return {"data": data, "summary": summary, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reference-year", type=int, default=2026)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = run_analysis(args.dataset, args.output_dir, args.reference_year)
    print("\nCluster summary:")
    print(result["summary"])
    print(f"\nMetrics: {result['metrics']}")
    print(f"\nFiles saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
