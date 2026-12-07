# Hyderabad Community Clinic Network — Patient Segmentation & Strategy Design

An end-to-end healthcare data analytics project developed during the **Data Analyst Internship at YuvaIntern (Henry Harvin India Education LLP)**. This repository cleans ~500,000 anonymised multi-hospital records, benchmarks RFM quantile scoring against K-Means clustering, validates temporal segment stability, and proposes ROI-backed operational strategies for a four-hospital community clinic network in Hyderabad.

---

## Problem Statement
A Hyderabad network of four community clinics treated all patients, departments, and doctors uniformly—spending scarce staff, bed, and outreach resources on low-engagement walk-ins while underserving high-value chronic and repeat cohorts. The objective was to segment the patient base into actionable, clinically distinct groups and design a measurable strategy for each.

---

## Key Highlights & Results
* **Data Cleaning (~500,000 OPD, IPD, Lab & Billing Rows):**
  * Parsed Date of Birth (DOB) entries stored as numeric age (~18% of rows).
  * Standardized free-text diagnoses into 12 clinical categories using Python Regex (`re`).
  * Deduplicated double-counted 18% GST (~14% of billing rows), correcting a **4.2% revenue inflation**.
* **Feature Engineering & Preprocessing:** Engineered patient-level Recency, Frequency, Monetary Value (RFM), YoY growth, and seasonal visit ratios; reduced right-skew via `log1p`, capped outliers at the 99th percentile, and scaled with `StandardScaler`.
* **Model Selection:** Benchmarked rule-based RFM quantiles against K-Means (`k = 2` to `8`). Selected **K-Means (`k = 4`)** via Elbow inflection and a peak **Silhouette Score of 0.54**, as it captures clinical load and seasonal behavior beyond spend alone.
* **Temporal Stability:** Re-running clustering across H1 vs. H2 confirmed **84.6% segment stability**.
* **Projected Impact:** Segment-specific interventions project **₹1.02 Crore in annual benefit** against **₹26 Lakh in implementation costs** (net benefit: ₹76 Lakh; ~3.9x benefit-to-cost ratio).

---

## Final Segment Profiles & Strategy

| Segment Name | Base Share | Revenue Share | Avg ALOS | Bed Occupancy | 30-Day Readmission | Recommended Action | Est. Cost | Est. Annual Benefit |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **High-Value Chronic Care** | 16% | 42% | 4.8 days | 86% | 18.5% | Dedicated care coordinator & chronic care plan | ₹12L | ₹45L (-20% readmissions) |
| **Frequent OPD Loyalists** | 28% | 31% | 1.4 days | 62% | 5.2% | Preventive lab bundles via WhatsApp | ₹6L | ₹28L (+15% basket size) |
| **Seasonal & Episodic** | 34% | 19% | 2.1 days | 71% | 7.8% | Pre-monsoon/winter vaccine & teleconsult drives | ₹5L | ₹18L |
| **Low-Engagement Walk-ins** | 22% | 8% | 0.5 days | 44% | 2.1% | Self-service kiosks & automated reminders | ₹3L | ₹11L (cost savings) |

---

## Visual Deliverables

### 1. Model Selection — Elbow & Silhouette Analysis (`k = 4`, Score = `0.54`)
![Elbow and Silhouette Plot](elbow_silhouette.png)

### 2. Patient Segment KPI Dashboard
![Segment KPI Dashboard](segment_kpi_dashboard.png)

### 3. Temporal Stability — H1 to H2 Segment Migration Matrix (`84.6%` Stability)
![H1 to H2 Segment Migration Matrix](segment_migration_matrix.png)

Tech Stack
Language: Python 3.x

Data Processing: Pandas, NumPy, Regex (re)

Modeling & Statistics: Scikit-learn (StandardScaler, KMeans, silhouette_score), SciPy

Visualization & Reporting: Matplotlib, Seaborn, Jupyter Notebook, MS Excel

---

## Repository Structure
```text
├── patient_segmentation_pipeline.py   # End-to-end cleaning, feature engineering & K-Means pipeline
├── segment_profiles.csv               # Final 4-segment KPI and ROI summary table
├── elbow_silhouette.png               # WCSS Elbow curve and Silhouette score plot (k = 2 to 8)
├── segment_kpi_dashboard.png          # 4-panel KPI comparison across segments
├── segment_migration_matrix.png       # H1 vs. H2 segment transition heatmap
└── README.md                          # Project documentation


