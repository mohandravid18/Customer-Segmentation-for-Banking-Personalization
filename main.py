# Imports (same as yours)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import warnings
import os
from math import pi

warnings.filterwarnings('ignore')

# ────────────────────────────────────────────────
# Create folder to save all plots
output_dir = 'customer_segmentation_plots'
os.makedirs(output_dir, exist_ok=True)
print(f"Plots will be saved in: ./{output_dir}/\n")

# ────────────────────────────────────────────────
# 1. Load Data - ADJUST PATH IF NEEDED
# Try these common variants one by one if you get FileNotFoundError
df = pd.read_csv('data/Credit Card Customer Data.csv')          # same folder as notebook
# df = pd.read_csv('data/Credit Card Customer Data.csv')   # uncomment if in 'data/' subfolder

print(df.head())
print(df.info())
print(df.describe())

# Drop IDs
df = df.drop(['Sl_No', 'Customer Key'], axis=1)

# ────────────────────────────────────────────────
# 2. EDA Quick Plots - Histograms
plt.figure(figsize=(12, 8))
for i, col in enumerate(df.columns, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[col], kde=True)
    plt.title(col)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '01_histograms_all_features.png'), dpi=150, bbox_inches='tight')
plt.close()   # Important: prevents memory buildup & display in some environments
print("Saved: 01_histograms_all_features.png")

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature Correlations')
plt.savefig(os.path.join(output_dir, '02_correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 02_correlation_heatmap.png")

# ────────────────────────────────────────────────
# 3. Feature Selection (RFM proxies)
features = ['Avg_Credit_Limit', 'Total_Credit_Cards', 'Total_visits_bank',
            'Total_visits_online', 'Total_calls_made']
X = df[features].copy()

# 4. Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. PCA for Visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print(f"Explained variance (2 components): {pca.explained_variance_ratio_.sum():.4f}")

# ────────────────────────────────────────────────
# 6. Elbow + Silhouette for Optimal K
inertia = []
sil_scores = []
K = range(2, 10)

for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(K, inertia, 'bx-')
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')

plt.subplot(1, 2, 2)
plt.plot(K, sil_scores, 'rx-')
plt.title('Silhouette Score')
plt.xlabel('Number of clusters')
plt.ylabel('Score')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '03_elbow_and_silhouette.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 03_elbow_and_silhouette.png")

# ────────────────────────────────────────────────
# Choose k (adjust after looking at the saved plot if needed)
optimal_k = 4

# 7. Fit Models
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

gmm = GaussianMixture(n_components=optimal_k, random_state=42)
gmm_labels = gmm.fit_predict(X_scaled)

# 8. Visualize PCA Scatter
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=kmeans_labels, palette='viridis')
plt.title('K-Means Clusters')

plt.subplot(1, 2, 2)
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=gmm_labels, palette='viridis')
plt.title('GMM Clusters')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, '04_pca_scatter_clusters.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 04_pca_scatter_clusters.png")

# ────────────────────────────────────────────────
# 9. Cluster Profiles
df['Cluster'] = kmeans_labels
cluster_summary = df.groupby('Cluster')[features].mean().round(2)
print("Cluster Profiles:\n", cluster_summary)

# 10. Radar Chart
categories = features
N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for i in range(optimal_k):
    values = cluster_summary.iloc[i].values.flatten().tolist()
    values += values[:1]
    ax.plot(angles, values, linewidth=2, linestyle='solid', label=f'Cluster {i}')
    ax.fill(angles, values, alpha=0.1)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=9)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.title('Customer Segment Profiles (Radar Chart)')
plt.savefig(os.path.join(output_dir, '05_radar_chart_segments.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: 05_radar_chart_segments.png")

# ────────────────────────────────────────────────
# 11. Actionable Insights (printed only)
print("\nBusiness Insights:")
for cluster in range(optimal_k):
    row = cluster_summary.iloc[cluster]
    size = len(df[df['Cluster'] == cluster])
    print(f"Cluster {cluster} ({size} customers):")
    if row['Avg_Credit_Limit'] > cluster_summary['Avg_Credit_Limit'].mean():
        print("  → High-value / Premium segment: Offer higher limits, rewards cards, exclusive perks.")
    if row['Total_visits_online'] > row['Total_visits_bank']:
        print("  → Digital-first customers: Push app-based services, online offers.")
    if row['Total_calls_made'] > cluster_summary['Total_calls_made'].mean():
        print("  → High-support / At-risk: Improve self-service, proactive outreach to reduce churn.")
    print()

print(f"\nAll 5 plots saved successfully in folder: '{output_dir}'")