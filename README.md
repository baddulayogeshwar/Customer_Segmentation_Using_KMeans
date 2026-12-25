# Customer Segmentation Using K-Means Clustering

## Project Overview
This project focuses on customer segmentation using Machine Learning and K-Means Clustering. It analyzes customer demographics, income, purchasing behavior, and spending patterns to group customers into meaningful segments.

An interactive dashboard built using Streamlit and Plotly allows users to explore customer segments and understand purchasing trends.

## Objectives
- Analyze customer demographics and purchasing behavior.
- Clean and preprocess the marketing campaign dataset.
- Apply K-Means clustering to identify customer groups.
- Determine an appropriate number of clusters using the Elbow Method.
- Visualize customer segments using PCA.
- Present insights through an interactive Streamlit dashboard.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit

## Machine Learning Algorithm
**K-Means Clustering**

The project uses K-Means to group customers based on selected features, including:
- Income
- Age
- Recency
- Web Purchases
- Catalog Purchases
- Store Purchases
- Total Spending

Feature scaling is performed using StandardScaler before clustering.

## Project Structure

```text
Customer_Segmentation_Using_KMeans/
│
├── Dataset/
│   └── marketing_campaign.csv
│
├── outputs/
│   ├── cluster_summary.csv
│   ├── customer_clusters.png
│   ├── elbow_method.png
│   └── segmented_customers.csv
│
├── app.py
├── customer_segmentation.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run Locally

1. Clone the repository:

```bash
git clone https://github.com/baddulayogeshwar/Customer_Segmentation_Using_KMeans.git
```

2. Open the project folder:

```bash
cd Customer_Segmentation_Using_KMeans
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the machine learning script if the output files are not already generated:

```bash
python customer_segmentation.py
```

5. Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

## Project Outputs
- Customer clusters generated using K-Means.
- Elbow Method visualization.
- PCA-based customer cluster visualization.
- Cluster summary report.
- Segmented customer dataset.
- Interactive dashboard with customer analysis and downloadable results.

## Live Demo
[Open Customer Segmentation Dashboard](ADD_YOUR_STREAMLIT_URL_HERE)

## GitHub Repository
https://github.com/baddulayogeshwar/Customer_Segmentation_Using_KMeans

## Author
**Baddula Yogeshwar**

B.Tech – Computer Science and Engineering (Data Science)

## Disclaimer
This project is developed for educational and internship purposes using a marketing campaign dataset.
