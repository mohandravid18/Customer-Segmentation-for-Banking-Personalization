# Customer Segmentation – Insights

This analysis segments 660 credit card customers into **4 distinct clusters** using RFM-style features and unsupervised learning (K‑Means, validated with PCA, elbow, and silhouette analysis).

---

## 1. Data Overview

- Dataset: 660 customers with 5 behavioral/monetary features after dropping identifiers:
  - Avg_Credit_Limit
  - Total_Credit_Cards
  - Total_visits_bank
  - Total_visits_online
  - Total_calls_made
- All features are numeric and complete (no missing values), enabling direct scaling and clustering.

Key distribution patterns:
- Avg_Credit_Limit is highly skewed, with a small group of very high-limit customers.
- Visits and calls are mostly low to moderate, with a few heavy-contact customers.

---

## 2. Methodology (High Level)

- StandardScaler applied to all 5 features for scale invariance.
- PCA (2 components) used for visualization, explaining ~83% of total variance.
- KMeans evaluated for K = 2…9 using:
  - **Elbow method** (inertia)
  - **Silhouette score**
- Optimal K chosen as **4 clusters**, then:
  - KMeans used for final segmentation.
  - Gaussian Mixture Model (GMM) fitted with the same K for comparison.
- Cluster profiles summarized via:
  - Group-wise means per feature.
  - Radar chart for visual segment comparison.

---

## 3. Cluster Profiles (KMeans)

Mean feature values per cluster (rounded):

- **Cluster 0** (199 customers)  
  - Avg_Credit_Limit ≈ 35,900  
  - Moderate credit limit, moderate cards/visits/calls  
  - Interpretation: **Mass‑market, stable users**  
  - Likely to respond to incremental limit increases and general rewards.

- **Cluster 1** (50 customers)  
  - Avg_Credit_Limit ≈ 141,000 (highest among all clusters)  
  - Higher online visits than bank visits  
  - Low Total_calls_made (≈ 1.08)  
  - Interpretation: **High‑value, digital‑first, low‑touch segment**  
  - Strategy:
    - Premium cards, higher limits, exclusive rewards/concierge.
    - Digital engagement: app-first experiences, targeted online offers.
    - Maintain low friction; avoid intrusive contact.

- **Cluster 2** (221 customers)  
  - Avg_Credit_Limit ≈ 12,200 (lowest among all clusters)  
  - Higher online visits than bank visits  
  - Highest Total_calls_made (≈ 6.92)  
  - Interpretation: **Low‑limit, digital‑first but high‑support / at‑risk segment**  
  - Strategy:
    - Improve self-service journeys (FAQs, chatbots, app support flows).
    - Proactive outreach to address pain points and reduce call volume.
    - Risk and churn monitoring; consider credit education or structured upgrades.

- **Cluster 3** (190 customers)  
  - Avg_Credit_Limit ≈ 31,200  
  - Balanced visits and relatively low calls  
  - Interpretation: **Mid‑value, branch‑inclined or balanced users**  
  - Strategy:
    - Cross-sell through branch and RM channels.
    - Hybrid engagement (branch + digital nudges).

---

## 4. Visual Insights

Artifacts generated (in `customer_segmentation_plots/`):

1. `01_histograms_all_features.png`  
   - Reveals skewness in Avg_Credit_Limit and distribution ranges for visits/calls.
   - <img width="1785" height="1184" alt="01_histograms_all_features" src="https://github.com/user-attachments/assets/ffa1a90d-8b0e-4097-944f-85c6325e4c9c" />


2. `02_correlation_heatmap.png`  
   - Shows relationships among RFM-like features; helps understand redundancy and drivers.
   - <img width="1126" height="960" alt="02_correlation_heatmap" src="https://github.com/user-attachments/assets/4a44e16c-1244-4e70-a50a-d5ea2bc9f7a4" />

3. `03_elbow_and_silhouette.png`  
   - Elbow: bend around K ≈ 4.  
   - Silhouette: supports K = 4 as a good trade-off between cohesion and separation.
   - <img width="1485" height="584" alt="03_elbow_and_silhouette" src="https://github.com/user-attachments/assets/058a57e8-5b67-4c7c-ae3a-8cf0830212ed" />


4. `04_pca_scatter_clusters.png`  
   - PCA scatter with KMeans vs GMM labels; visually confirms 4 reasonably separable groups.
   - <img width="1785" height="734" alt="04_pca_scatter_clusters" src="https://github.com/user-attachments/assets/5b3424fa-fe7a-453a-8a01-d25d73c989f2" />

5. `05_radar_chart_segments.png`  
   - Radar chart makes cluster differences in limit, visits, and calls intuitively apparent.4
   - <img width="1240" height="1051" alt="05_radar_chart_segments" src="https://github.com/user-attachments/assets/bf603d10-527c-4710-869c-e810dde0707f" />

---

## 5. Business Actions Summary

- **Premium (Cluster 1)**  
  - Focus: retention, exclusivity, high-limit products, digital-first campaigns.

- **At‑risk / High-support (Cluster 2)**  
  - Focus: service improvement, self-service tooling, churn prevention, root-cause analysis of frequent calls.

- **Mass & Mid Segments (Clusters 0 & 3)**  
  - Focus: scalable rewards, targeted limit upgrades, cross-sell of banking/credit products via appropriate channel (digital vs branch).

This segmentation framework can be extended by:
- Adding demographic, delinquency, or transactional intensity features.
- Validating with downstream KPIs (spend, NPS, churn) to refine segment definitions.
