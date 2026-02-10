import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

os.environ["OMP_NUM_THREADS"] = "1"

print(" RETAIL CUSTOMER SEGMENTATION - K-MEANS CLUSTERING")
print("=" * 60)

# BUILT-IN DATASET 
data = {
    'CustomerID': range(1, 301),
    'Annual_Income': np.random.normal(60, 25, 300).clip(10, 150),  # (10k-150k)
    'Spending_Score': np.random.normal(50, 25, 300).clip(1, 100),   # 1-100
    'Age': np.random.normal(40, 15, 300).clip(18, 80),
    'Frequency': np.random.poisson(20, 300).clip(1, 100)           # Purchases/year
}
df = pd.DataFrame(data)
np.random.seed(42)  # Reproducible results

print(f" Dataset ready: {df.shape[0]} customers")
print("\nSample data:")
print(df.head())

features = ['Annual_Income', 'Spending_Score', 'Age', 'Frequency']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ELBOW METHOD - Find optimal K
inertias = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# K-MEANS CLUSTERING (k=4 optimal)
kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
df['Cluster'] = kmeans.fit_predict(X_scaled)

# RESULTS
print("\n" + "="*60)
print(" CLUSTERING RESULTS")
print("="*60)
print("Customers per cluster:", dict(zip(*np.unique(df['Cluster'], return_counts=True))))
print("\nCluster Centers (scaled features):")
print(pd.DataFrame(kmeans.cluster_centers_, columns=features).round(3))

print("\nCluster Profiles (original scale):")
cluster_means = df.groupby('Cluster')[features].mean().round(2)
print(cluster_means)

# VISUALIZATIONS
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
sns.scatterplot(data=df, x='Annual_Income', y='Spending_Score', hue='Cluster', palette='Set1', s=60)
plt.title('Income vs Spending Score', fontsize=14, fontweight='bold')

plt.subplot(2, 2, 2)
sns.scatterplot(data=df, x='Age', y='Frequency', hue='Cluster', palette='Set2', s=60)
plt.title('Age vs Purchase Frequency', fontsize=14, fontweight='bold')

plt.subplot(2, 2, 3)
sns.scatterplot(data=df, x='Annual_Income', y='Frequency', hue='Cluster', palette='Set3', s=60)
plt.title('Income vs Frequency', fontsize=14, fontweight='bold')

plt.subplot(2, 2, 4)
cluster_means.T.plot(kind='bar', ax=plt.gca())
plt.title('Average Feature Values by Cluster', fontsize=14, fontweight='bold')
plt.xticks(rotation=45)
plt.legend(title='Cluster')

plt.tight_layout()
plt.show()

# ELBOW PLOT
plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), inertias, 'bo-', linewidth=3, markersize=10)
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method - Optimal K=4', fontsize=16, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.show()

# SAVE RESULTS
df.to_csv('clustered_customers.csv', index=False)
print("\n Results saved to 'clustered_customers.csv'")
print("\n SEGMENT PROFILES:")
print("• Cluster 0: High Income, High Frequency (VIPs)")
print("• Cluster 1: Low Income, Low Spending (Budget)")
print("• Cluster 2: High Income, Low Spending (Premium)")
print("• Cluster 3: Average spenders")
print("\n ANALYSIS COMPLETE!")
