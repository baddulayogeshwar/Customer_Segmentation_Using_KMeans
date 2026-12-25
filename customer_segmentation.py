
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import os

# 1. Create output folder
os.makedirs("outputs", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("Dataset/marketing_campaign.csv", sep="\t")

print("\n========== DATASET LOADED ==========")
print(df.head())

# 3. Dataset information
print("\nDataset Shape:", df.shape)
print("\nColumn Names:")
print(df.columns.tolist())

# 4. Data cleaning
df = df.drop_duplicates()

df["Income"] = df["Income"].fillna(df["Income"].median())

# Calculate customer age
df["Age"] = 2026 - df["Year_Birth"]

# Calculate total spending
spending_columns = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

df["Total_Spending"] = df[spending_columns].sum(axis=1)

# 5. Select features
features = [
    "Income",
    "Age",
    "Recency",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "Total_Spending"
]

X = df[features].copy()

# Handle missing and infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

# 6. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 7. Elbow Method
inertia = []

for k in range(2, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_scaled)
    inertia.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 11), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.grid()
plt.savefig("outputs/elbow_method.png")
plt.close()

# 8. Apply K-Means
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 9. Evaluate model
score = silhouette_score(X_scaled, df["Cluster"])

print("\nSilhouette Score:", round(score, 3))

# 10. PCA visualization
pca = PCA(n_components=2)
pca_result = pca.fit_transform(X_scaled)

df["PCA1"] = pca_result[:, 0]
df["PCA2"] = pca_result[:, 1]

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="PCA1",
    y="PCA2",
    hue="Cluster",
    palette="viridis",
    s=40
)

plt.title("Customer Segmentation using K-Means")
plt.savefig("outputs/customer_clusters.png")
plt.close()

# 11. Cluster analysis
summary = df.groupby("Cluster").agg(
    Customer_Count=("ID", "count"),
    Average_Income=("Income", "mean"),
    Average_Age=("Age", "mean"),
    Average_Spending=("Total_Spending", "mean"),
    Average_Web_Purchases=("NumWebPurchases", "mean")
).round(2)

print("\n========== CUSTOMER SEGMENT SUMMARY ==========")
print(summary)

# 12. Save output
df.to_csv("outputs/segmented_customers.csv", index=False)
summary.to_csv("outputs/cluster_summary.csv")

print("\n========== PROJECT COMPLETED ==========")
print("Output files saved inside outputs folder.")
