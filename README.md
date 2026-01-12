# Customer Segmentation for Credit Card Users Using Unsupervised Learning

## Project Overview
This project performs **customer segmentation** on credit card holders using unsupervised machine learning techniques. It identifies distinct customer groups based on behavioral and financial patterns to enable targeted marketing, personalized offerings, and improved customer relationship management in banking.

**Key Highlights:**
- Used **K-Means** and **Gaussian Mixture Model (GMM)** for clustering.
- Applied **PCA** for 2D visualization of clusters.
- Determined optimal number of clusters using **Elbow Method** and **Silhouette Score**.
- Generated comprehensive visualizations: histograms, correlation heatmap, elbow/silhouette plots, PCA scatter plots, and a radar chart for cluster profiling.
- Provided actionable **business insights** for each segment (e.g., premium, digital-first, high-support customers).

## Dataset
- **File**: `Credit Card Customer Data.csv`
- **Source**: Commonly used public dataset for credit card customer analysis (often available on Kaggle or analytics platforms).
- **Key Features Used** (RFM-like proxies):
  - `Avg_Credit_Limit`: Average credit limit
  - `Total_Credit_Cards`: Number of credit cards owned
  - `Total_visits_bank`: Number of bank visits
  - `Total_visits_online`: Number of online visits
  - `Total_calls_made`: Number of customer service calls
- **Sample Size**: Typically ~660 customers

**Note**: Place the dataset in a folder named `data/` or in the same directory as the script. Adjust the path in the code if needed.

## Project Structure
.
├── customer_segmentation_plots/
│   ├── 01_histograms_all_features.png       # Distribution of all features
│   ├── 02_correlation_heatmap.png           # Feature correlations
│   ├── 03_elbow_and_silhouette.png          # Cluster optimization plots
│   ├── 04_pca_scatter_clusters.png          # K-Means vs GMM clusters in 2D
│   └── 05_radar_chart_segments.png          # Radar chart comparing segment profiles
├── data/
│   └── Credit Card Customer Data.csv        # Input dataset (user-provided)
├── customer_segmentation.py                 # Main script
└── README.md                                # This file
text
