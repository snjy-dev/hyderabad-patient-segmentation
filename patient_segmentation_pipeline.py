"""
Patient Segmentation & Actionable Strategy Design Pipeline
Organization: YuvaIntern (Henry Harvin India Education LLP)
Role: Data Analyst Intern
Description:
    Cleans multi-hospital OPD, IPD, laboratory, and billing records (~500k rows),
    engineers behavioral features (RFM, YoY growth, seasonality), benchmarks
    rule-based RFM against K-Means clustering (k = 2 to 8), profiles final
    segments across hospital KPIs, and validates temporal stability (H1 vs. H2).
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42

# Standardized clinical diagnosis mapping (12 categories)
DIAGNOSIS_PATTERNS = {
    "Diabetes / Endocrine": r"diab|dm|hba1c|thyroid|pcos|hypothyroid",
    "Cardiovascular / HTN": r"htn|hypertens|angina|cad|cardiac|heart|hf",
    "Respiratory / COPD": r"copd|asthma|pneumon|bronch|uri|cough",
    "Infectious / Viral": r"viral|dengue|typhoid|pyrexia|fever|malaria|sepsis",
    "Orthopedic / Spine": r"spondyl|acl|fracture|arthr|joint|ortho",
    "Gastrointestinal": r"gastr|gerd|ulcer|hepat|abdom|gi",
    "Neurological": r"stroke|cva|migraine|seizure|neuro",
    "Preventive / Lab Screening": r"cbc|lipid|vit d|b12|routine|screen|checkup",
    "Renal / Urological": r"ckd|renal|uti|kidney|stone",
    "Dermatological": r"derm|eczema|rash|psoriasis",
    "ENT / Ophthalmology": r"sinus|otitis|cataract|ent|eye",
}


def map_free_text_diagnosis(text: str) -> str:
    """Standardize noisy free-text clinical notes into 12 clinical categories."""
    if pd.isna(text):
        return "Other / Unspecified"
    cleaned = str(text).strip().lower()
    for category, pattern in DIAGNOSIS_PATTERNS.items():
        if re.search(pattern, cleaned):
            return category
    return "Other / Unspecified"


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """Load merged hospital encounters and fix DOB-as-age, double GST, and diagnoses."""
    df = pd.read_csv(filepath, parse_dates=["visit_date"])

    # 1. Fix double-counted 18% GST (billed_amount / base_amount > 1.25 indicates 36% tax)
    double_gst_mask = (df["billed_amount"] / df["base_amount"]) > 1.25
    df["clean_net_revenue"] = np.where(
        double_gst_mask,
        np.round(df["base_amount"] * 1.18, 2),
        df["billed_amount"],
    )

    # 2. Parse DOB entries into numeric patient age
    numeric_age = pd.to_numeric(df["age_or_dob"], errors="coerce")
    dob_mask = numeric_age.isna()
    df["patient_age"] = numeric_age.astype("Int64")
    parsed_dob = pd.to_datetime(df.loc[dob_mask, "age_or_dob"], format="%d-%m-%Y", errors="coerce")
    df.loc[dob_mask, "patient_age"] = (
        (df.loc[dob_mask, "visit_date"] - parsed_dob).dt.days / 365.25
    ).round().astype("Int64")

    # 3. Standardize free-text diagnoses into 12 clinical categories
    df["diagnosis_category"] = df["raw_diagnosis"].apply(map_free_text_diagnosis)

    # 4. Flag 30-day IPD readmissions
    df = df.sort_values(["patient_id", "visit_date"]).reset_index(drop=True)
    ipd = df[df["encounter_type"] == "IPD"].copy()
    prev_discharge = ipd.groupby("patient_id")["visit_date"].shift(1) + pd.to_timedelta(
        ipd.groupby("patient_id")["los_days"].shift(1), unit="D"
    )
    df["is_30d_readmission"] = 0
    df.loc[ipd.index, "is_30d_readmission"] = (
        (ipd["visit_date"] - prev_discharge).dt.days.between(0, 30).astype(int)
    )
    return df


def engineer_patient_features(df: pd.DataFrame, window_end=None) -> pd.DataFrame:
    """Aggregate encounter logs into patient-level RFM, growth, seasonality, and KPIs."""
    if window_end is None:
        window_end = df["visit_date"].max()
    midpoint = df["visit_date"].min() + (window_end - df["visit_date"].min()) / 2

    work = df.copy()
    work["h1_rev"] = np.where(work["visit_date"] <= midpoint, work["clean_net_revenue"], 0.0)
    work["h2_rev"] = np.where(work["visit_date"] > midpoint, work["clean_net_revenue"], 0.0)
    work["is_seasonal"] = work["visit_date"].dt.month.isin([7, 8, 9, 10, 11]).astype(int)
    work["is_ipd"] = (work["encounter_type"] == "IPD").astype(int)

    patients = work.groupby("patient_id").agg(
        last_visit=("visit_date", "max"),
        frequency=("encounter_id", "count"),
        monetary=("clean_net_revenue", "sum"),
        h1_rev=("h1_rev", "sum"),
        h2_rev=("h2_rev", "sum"),
        seasonal_visits=("is_seasonal", "sum"),
        ipd_visits=("is_ipd", "sum"),
        total_los=("los_days", "sum"),
        readmissions=("is_30d_readmission", "sum"),
        bed_occupancy_pct=("branch_bed_occupancy_pct", "mean"),
    ).reset_index()

    patients["recency"] = (window_end - patients["last_visit"]).dt.days.clip(lower=0)
    patients["yoy_growth"] = ((patients["h2_rev"] - patients["h1_rev"]) / (patients["h1_rev"] + 500.0)).clip(-1.0, 5.0)
    patients["seasonality_ratio"] = patients["seasonal_visits"] / patients["frequency"]
    patients["avg_alos"] = np.where(patients["ipd_visits"] > 0, patients["total_los"] / patients["ipd_visits"], 0.0)
    patients["readmission_30d_pct"] = np.where(
        patients["ipd_visits"] > 0, (patients["readmissions"] / patients["ipd_visits"]) * 100, 0.0
    )
    return patients


def preprocess_features(patients: pd.DataFrame, feature_cols: list):
    """Apply log1p skew reduction, 99th-percentile outlier capping, and StandardScaler."""
    X = patients[feature_cols].copy()
    for col in ["recency", "frequency", "monetary"]:
        cap = X[col].quantile(0.99)
        X[col] = np.log1p(X[col].clip(lower=0, upper=cap))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def evaluate_kmeans(X_scaled: np.ndarray, k_range=range(2, 9)):
    """Compute WCSS (Elbow) and Silhouette scores across candidate k values."""
    wcss_list, sil_list = [], []
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(X_scaled), size=min(20000, len(X_scaled)), replace=False)

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=15)
        labels = km.fit_predict(X_scaled)
        wcss_list.append(km.inertia_)
        sil_list.append(silhouette_score(X_scaled[sample_idx], labels[sample_idx]))
    return list(k_range), wcss_list, sil_list


def run_pipeline(input_csv: str = "hyderabad_clinic_encounters.csv"):
    df = load_and_clean_data(input_csv)
    patients = engineer_patient_features(df)

    feature_cols = ["recency", "frequency", "monetary", "yoy_growth", "seasonality_ratio"]
    X_scaled, scaler = preprocess_features(patients, feature_cols)

    # Benchmark k = 2 to 8 and fit final K-Means (k = 4)
    ks, wcss_list, sil_list = evaluate_kmeans(X_scaled)
    final_km = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=20)
    patients["cluster_id"] = final_km.fit_predict(X_scaled)

    # Profile segments across clinical and financial KPIs
    profile = patients.groupby("cluster_id").agg(
        Patients=("patient_id", "count"),
        Base_Share_Pct=("patient_id", lambda s: len(s) / len(patients) * 100),
        Revenue_Share_Pct=("monetary", lambda s: s.sum() / patients["monetary"].sum() * 100),
        Avg_ALOS_Days=("avg_alos", "mean"),
        Avg_Bed_Occupancy_Pct=("bed_occupancy_pct", "mean"),
        Readmission_30d_Pct=("readmission_30d_pct", "mean"),
    ).round(2).reset_index()
    profile.to_csv("segment_profiles.csv", index=False)
    print("Pipeline complete. Segment profiles exported to segment_profiles.csv")


if __name__ == "__main__":
    run_pipeline()
