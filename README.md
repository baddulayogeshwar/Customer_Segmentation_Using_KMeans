# Customer Segmentation Using K-Means

A Python machine-learning project that segments customers from a marketing campaign dataset using K-Means clustering. It includes exploratory preparation, feature scaling, cluster evaluation, PCA visualization, and a Streamlit dashboard.

## Project goals

- Prepare customer and purchase-behaviour data for clustering.
- Explore an appropriate number of clusters using the elbow method.
- Group customers using K-Means.
- Review cluster separation with a silhouette score.
- Summarize customer characteristics and explore segments interactively.

## Dataset

Place the tab-separated marketing campaign file at `Dataset/marketing_campaign.csv`. The current script reads this exact path and uses customer income, age, recency, purchase-channel counts, and total product spending.

## Technology

- Python, Pandas, NumPy
- Matplotlib, Seaborn, Plotly
- scikit-learn (StandardScaler, KMeans, PCA, silhouette_score)
- Streamlit

## Repository structure

```text
Customer_Segmentation_Using_KMeans/
├── Dataset/
│   └── marketing_campaign.csv
├── outputs/                    # generated files
├── app.py                      # interactive Streamlit dashboard
├── customer_segmentation.py    # preprocessing and clustering
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/baddulayogeshwar/Customer_Segmentation_Using_KMeans.git
cd Customer_Segmentation_Using_KMeans
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the analysis

```bash
python customer_segmentation.py
```

The script writes the elbow plot, PCA cluster plot, segmented customer data, and cluster summary to `outputs/`.

## Run the dashboard

```bash
streamlit run app.py
```

The dashboard displays customer and cluster KPIs, customer distribution, income-versus-spending patterns, age distribution, purchase-channel comparisons, a segment summary, and a CSV download. If the segmented output does not exist, the app attempts to run the analysis script.

## Methodology

1. Remove duplicate rows and impute missing income values with the median.
2. Derive customer age and total spending.
3. Select customer income, age, recency, purchase counts, and total spending.
4. Standardize selected features.
5. Calculate inertia for candidate cluster counts from 2 through 10.
6. Fit a four-cluster K-Means model (the current choice in the script).
7. Calculate the silhouette score and project features to two PCA dimensions for plotting.
8. Export segmented records and a cluster-level summary.

## Important interpretation note

The current implementation fixes the final cluster count at four; the elbow curve is generated for exploration but does not automatically select the cluster count. Review the silhouette score and segment profiles before drawing business conclusions. The age calculation uses 2026 as its reference year and should be updated when rerunning the project in a different year.

## Author

**Baddula Yogeshwar** · [GitHub](https://github.com/baddulayogeshwar) · [LinkedIn](https://www.linkedin.com/in/yogeshwar-baddula/)
