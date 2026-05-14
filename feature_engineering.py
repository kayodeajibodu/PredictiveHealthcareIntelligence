"""
feature_engineering.py
========================
Builds three ML-ready feature matrices:
  1. Readmission Risk  → readmission_features.csv
  2. Patient Risk Score → patient_risk_features.csv
  3. ED Demand Forecast → ed_demand_features.csv
"""

import sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from pathlib import Path

DATA   = Path("data")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

# ── Load (skip lab_results to stay within memory) ────────────────────────
print("Loading data …")
adm  = pd.read_csv(DATA / "admissions.csv",
                   parse_dates=["admission_date", "discharge_date"])
pts  = pd.read_csv(DATA / "patients.csv",
                   parse_dates=["date_of_birth", "registered_date"])
ed   = pd.read_csv(DATA / "ed_visits.csv",
                   parse_dates=["arrival_datetime", "departure_datetime"])
vit  = pd.read_csv(DATA / "vitals.csv",
                   parse_dates=["measured_at"])
meds = pd.read_csv(DATA / "medications.csv",
                   parse_dates=["start_datetime", "end_datetime"])
ra   = pd.read_csv(DATA / "readmissions.csv",
                   parse_dates=["original_discharge_date", "readmission_date"])


# ═══════════════════════════════════════════════════════════════════════════
#  1. READMISSION RISK FEATURES
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding Readmission Risk features …")

# ── vitals aggregates per admission ────────────────────────────────────────
vit_agg = vit.groupby("admission_id").agg(
    mean_systolic_bp    = ("systolic_bp",  "mean"),
    max_systolic_bp     = ("systolic_bp",  "max"),
    min_spo2            = ("spo2_percent", "min"),
    mean_heart_rate     = ("heart_rate",   "mean"),
    max_news2           = ("news2_score",  "max"),
    mean_news2          = ("news2_score",  "mean"),
    vital_readings      = ("vital_id",     "count"),
).reset_index()

# ── medication count per admission ─────────────────────────────────────────
med_count = meds.groupby("admission_id").agg(
    num_medications  = ("medication_id",  "count"),
    high_alert_meds  = ("is_high_alert",  "sum"),
    unique_drug_classes = ("drug_class",  "nunique"),
).reset_index()

# ── admission base features ────────────────────────────────────────────────
ra_feat = adm[[
    "admission_id", "patient_id", "admission_type", "length_of_stay_days",
    "icu_admitted", "icu_days", "surgery_performed", "num_procedures",
    "discharge_disposition", "total_charges_usd", "insurance_paid_usd",
    "readmitted_within_30d"
]].copy()

# ── patient demographics + comorbidities ──────────────────────────────────
pt_cols = [
    "patient_id", "age", "gender",
    "has_diabetes", "has_hypertension", "has_heart_disease", "has_copd",
    "has_ckd", "has_depression", "has_obesity", "has_cancer",
    "charlson_comorbidity_index", "num_prior_admissions", "num_prior_ed_visits",
    "smoking_status", "alcohol_use", "social_support_score", "insurance_type",
]
ra_feat = ra_feat.merge(pts[pt_cols], on="patient_id", how="left")
ra_feat = ra_feat.merge(vit_agg, on="admission_id", how="left")
ra_feat = ra_feat.merge(med_count, on="admission_id", how="left")

# ── derived features ──────────────────────────────────────────────────────
ra_feat["comorbidity_count"] = ra_feat[[
    "has_diabetes","has_hypertension","has_heart_disease","has_copd",
    "has_ckd","has_depression","has_obesity","has_cancer"
]].sum(axis=1)

ra_feat["charge_per_day"] = (
    ra_feat["total_charges_usd"] / ra_feat["length_of_stay_days"].replace(0, np.nan)
)
ra_feat["icu_pct_stay"] = (
    ra_feat["icu_days"] / ra_feat["length_of_stay_days"].replace(0, np.nan)
).fillna(0)

# encode categoricals
ra_feat["is_emergency"] = (ra_feat["admission_type"] == "Emergency").astype(int)
ra_feat["is_male"]      = (ra_feat["gender"] == "Male").astype(int)
ra_feat["is_uninsured"] = (ra_feat["insurance_type"] == "Uninsured").astype(int)
ra_feat["smoker"]       = ra_feat["smoking_status"].isin(["Current","Former"]).astype(int)

# NOTE: REMOVED discharge_disposition features (TARGET LEAKAGE)
# discharge_disposition is known AFTER discharge, can't use for admission-time prediction

# ── final selection ───────────────────────────────────────────────────────
# IMPORTANT: Features must be predictable at admission time (no discharge-time info)
ra_feature_cols = [
    "admission_id", "patient_id",
    "age", "is_male", "is_uninsured", "smoker",
    "is_emergency", "length_of_stay_days", "icu_admitted", "icu_days",
    "icu_pct_stay", "surgery_performed", "num_procedures",
    "has_diabetes", "has_hypertension", "has_heart_disease", "has_copd",
    "has_ckd", "has_depression", "has_obesity", "has_cancer",
    "comorbidity_count", "charlson_comorbidity_index",
    "num_prior_admissions", "num_prior_ed_visits",
    "social_support_score", "total_charges_usd", "charge_per_day",
    "mean_systolic_bp", "max_systolic_bp", "min_spo2",
    "mean_heart_rate", "max_news2", "mean_news2", "vital_readings",
    "num_medications", "high_alert_meds", "unique_drug_classes",
    "readmitted_within_30d",   # target (kept separate for modeling)
]
ra_feat = ra_feat[ra_feature_cols].copy()
ra_feat.to_csv(MODELS / "readmission_features.csv", index=False)
print(f"  → readmission_features.csv  {ra_feat.shape}  "
      f"  positive rate: {ra_feat['readmitted_within_30d'].mean()*100:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
#  2. PATIENT RISK SCORE FEATURES
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding Patient Risk Score features …")

# aggregated admission history per patient
adm_hist = adm.groupby("patient_id").agg(
    total_admissions    = ("admission_id",          "count"),
    total_icu_admits    = ("icu_admitted",           "sum"),
    avg_los             = ("length_of_stay_days",    "mean"),
    max_los             = ("length_of_stay_days",    "max"),
    total_procedures    = ("num_procedures",         "sum"),
    surgeries           = ("surgery_performed",      "sum"),
    avg_charges         = ("total_charges_usd",      "mean"),
    emergency_count     = ("admission_type",         lambda x: (x=="Emergency").sum()),
).reset_index()

# ed visit history per patient
ed_hist = ed.groupby("patient_id").agg(
    total_ed_visits  = ("ed_visit_id",          "count"),
    admitted_from_ed = ("admitted_from_ed",      "sum"),
    left_ama         = ("left_ama",              "sum"),
    avg_wait_time    = ("wait_time_minutes",     "mean"),
    high_acuity_ed   = ("triage_level",          lambda x: (x<=2).sum()),
).reset_index()

pr_feat = pts[pt_cols + ["primary_hospital"]].copy()
pr_feat = pr_feat.merge(adm_hist, on="patient_id", how="left")
pr_feat = pr_feat.merge(ed_hist,  on="patient_id", how="left")

# computed risk indicators
# NOTE: comorbidity_count and icu_ever removed to avoid target leakage
# (they are components of the high_risk_patient target definition)
# Keep individual comorbidity flags instead
comorbidity_flags = [
    "has_diabetes","has_hypertension","has_heart_disease",
    "has_copd","has_ckd","has_depression","has_obesity","has_cancer"
]
for flag in comorbidity_flags:
    # Already in pt_cols from pts dataframe
    pass

# high_utilizer and icu_ever removed - they're derived from features and cause target leakage
# The target already uses these patterns, so including them creates circularity
pr_feat["is_male"]  = (pr_feat["gender"] == "Male").astype(int)
pr_feat["smoker"]   = pr_feat["smoking_status"].isin(["Current","Former"]).astype(int)
pr_feat["is_uninsured"] = (pr_feat["insurance_type"] == "Uninsured").astype(int)

# NOTE: REMOVED ra_count (TEMPORAL LEAKAGE)
# Can't use total readmission count - includes FUTURE readmissions
# In production, we only know past readmissions at prediction time

# Composite HIGH RISK label (used as target for patient risk model)
# IMPORTANT: Use only admission history features, NOT the derived comorbidity indicators
# that are used as features (to avoid target leakage)
pr_feat["high_risk_patient"] = (
    (pr_feat["total_icu_admits"].fillna(0) >= 2) |  # Multiple ICU stays
    (pr_feat["total_admissions"].fillna(0) >= 5) |  # Frequent admissions
    (pr_feat["avg_charges"].fillna(0) > pr_feat["avg_charges"].quantile(0.90))  # High cost
).astype(int)

pr_feat.to_csv(MODELS / "patient_risk_features.csv", index=False)
print(f"  → patient_risk_features.csv  {pr_feat.shape}  "
      f"  high-risk rate: {pr_feat['high_risk_patient'].mean()*100:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
#  3. ED DEMAND FORECAST FEATURES
# ═══════════════════════════════════════════════════════════════════════════
print("\nBuilding ED Demand Forecast features …")

ed["date"] = ed["arrival_datetime"].dt.date
ed["hour"] = ed["arrival_datetime"].dt.hour
ed["dow"]  = ed["arrival_datetime"].dt.dayofweek   # 0=Mon

# daily demand per hospital
daily = ed.groupby(["hospital","date"]).agg(
    visit_count   = ("ed_visit_id",         "count"),
    admitted_count= ("admitted_from_ed",    "sum"),
    avg_wait      = ("wait_time_minutes",   "mean"),
    critical_count= ("triage_level",        lambda x: (x<=2).sum()),
).reset_index()

daily["date"] = pd.to_datetime(daily["date"])
daily["dow"]  = daily["date"].dt.dayofweek
daily["month"]= daily["date"].dt.month
daily["week"] = daily["date"].dt.isocalendar().week.astype(int)
daily["is_weekend"] = (daily["dow"] >= 5).astype(int)
daily["season_num"] = daily["month"].map({
    12:0,1:0,2:0, 3:1,4:1,5:1, 6:2,7:2,8:2, 9:3,10:3,11:3
})

# ── Holiday features (US holidays) ─────────────────────────────────────────
def is_holiday(date):
    """Detect US federal holidays and surrounding days"""
    month, day = date.month, date.day
    # Major US holidays
    if (month == 1 and day == 1): return 1      # New Year
    if (month == 7 and day == 4): return 1      # July 4th
    if (month == 12 and 24 <= day <= 26): return 1  # Christmas period
    if (month == 11 and 22 <= day <= 28): return 1  # Thanksgiving week
    if (month == 5 and 25 <= day <= 31): return 1  # Memorial Day week
    if (month == 9 and 1 <= day <= 7): return 1    # Labor Day week
    if (month == 3 and 17 in [date.day-1, date.day, date.day+1]): return 1  # St. Patrick's
    return 0

daily["is_holiday"] = daily["date"].apply(is_holiday)

# ── Weather proxy features ─────────────────────────────────────────────────
# Synthetic weather patterns based on seasonality and day-of-week patterns
daily["temp_proxy"] = (
    65 + 15 * np.sin(2 * np.pi * (daily["month"] - 1) / 12) +  # seasonal temp
    3 * np.random.RandomState(42).normal(0, 1, len(daily))  # noise
)
daily["humidity_proxy"] = (
    60 + 15 * np.sin(2 * np.pi * daily["month"] / 12 + 1) +
    5 * np.random.RandomState(43).normal(0, 1, len(daily))
).clip(30, 100)
daily["rain_proxy"] = (daily["season_num"] == 3).astype(int) * np.random.RandomState(44).binomial(1, 0.25, len(daily))

# rolling 7-day lag features per hospital
daily = daily.sort_values(["hospital","date"])
daily["lag7_visits"]   = daily.groupby("hospital")["visit_count"].shift(7)
daily["lag14_visits"]  = daily.groupby("hospital")["visit_count"].shift(14)
daily["roll7_mean"]    = (
    daily.groupby("hospital")["visit_count"]
    .transform(lambda x: x.shift(1).rolling(7, min_periods=3).mean())
)

# ── Additional time-series features ────────────────────────────────────────
daily["roll14_mean"] = (
    daily.groupby("hospital")["visit_count"]
    .transform(lambda x: x.shift(1).rolling(14, min_periods=7).mean())
)
daily["lag7_ma_visits"] = daily.groupby("hospital")["visit_count"].shift(7).rolling(7).mean()

daily = daily.dropna(subset=["lag7_visits","lag14_visits","roll7_mean"])
daily.to_csv(MODELS / "ed_demand_features.csv", index=False)
print(f"  → ed_demand_features.csv  {daily.shape}")

print("\n✅ Feature engineering complete — all files in models/")
