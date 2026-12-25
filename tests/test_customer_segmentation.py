"""Tests for the customer segmentation pipeline."""

import pandas as pd
import pytest

from customer_segmentation import (
    REQUIRED_COLUMNS,
    load_data,
    prepare_features,
    run_analysis,
)


def sample_data(rows: int = 48) -> pd.DataFrame:
    """Build deterministic data with enough variation for four clusters."""
    data = {
        "ID": range(1, rows + 1),
        "Year_Birth": [1960 + (i * 7) % 40 for i in range(rows)],
        "Income": [30000 + (i * 1703) % 70000 for i in range(rows)],
        "Recency": [(i * 11) % 100 for i in range(rows)],
        "NumWebPurchases": [(i * 3) % 15 for i in range(rows)],
        "NumCatalogPurchases": [(i * 5) % 12 for i in range(rows)],
        "NumStorePurchases": [(i * 7) % 18 for i in range(rows)],
    }
    spending = [
        "MntWines", "MntFruits", "MntMeatProducts",
        "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    ]
    for index, column in enumerate(spending, start=1):
        data[column] = [(i * index * 13) % (500 + index * 50) for i in range(rows)]
    return pd.DataFrame(data)


def test_load_data_reads_tab_separated_file(tmp_path):
    path = tmp_path / "campaign.tsv"
    sample_data().to_csv(path, sep="\t", index=False)

    result = load_data(path)

    assert len(result) == 48
    assert REQUIRED_COLUMNS.issubset(result.columns)


def test_load_data_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_data(tmp_path / "missing.tsv")


def test_load_data_rejects_missing_columns(tmp_path):
    path = tmp_path / "incomplete.tsv"
    pd.DataFrame({"ID": [1], "Income": [1000]}).to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_data(path)


def test_prepare_features_removes_duplicates_and_handles_missing_values():
    frame = sample_data()
    frame.loc[0, "Income"] = None
    frame.loc[1, "MntWines"] = None
    frame = pd.concat([frame, frame.iloc[[2]]], ignore_index=True)

    cleaned, features = prepare_features(frame, reference_year=2026)

    assert len(cleaned) == 48
    assert features.isna().sum().sum() == 0
    assert "Total_Spending" in cleaned.columns
    assert cleaned.loc[0, "Age"] == 2026 - cleaned.loc[0, "Year_Birth"]


def test_run_analysis_creates_expected_outputs(tmp_path):
    dataset = tmp_path / "campaign.tsv"
    output_dir = tmp_path / "results"
    sample_data().to_csv(dataset, sep="\t", index=False)

    result = run_analysis(dataset, output_dir, reference_year=2026)

    assert result["metrics"]["records_analyzed"] == 48
    assert result["metrics"]["clusters"] == 4
    assert -1 <= result["metrics"]["silhouette_score"] <= 1
    for filename in (
        "segmented_customers.csv",
        "cluster_summary.csv",
        "model_metrics.csv",
        "elbow_method.png",
        "customer_clusters.png",
    ):
        assert (output_dir / filename).is_file()


def test_run_analysis_rejects_too_few_rows(tmp_path):
    dataset = tmp_path / "small.tsv"
    sample_data(4).to_csv(dataset, sep="\t", index=False)

    with pytest.raises(ValueError, match="Need more than 4 valid customers"):
        run_analysis(dataset, tmp_path / "results")
