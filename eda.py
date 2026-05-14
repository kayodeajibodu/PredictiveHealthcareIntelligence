"""
eda.py  –  Exploratory Data Analysis
=====================================
Produces charts + a written EDA summary for all 8 datasets.
Run:  python eda.py
"""

import sys, warnings
sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from utils.data_loader import load_all

# ── output dir ──────────────────────────────────────────────────────────────
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="Blues_d", font_scale=0.95)
BLUE  = "#1A6FB5"
RED   = "#D94F3D"
GREEN = "#2CA25F"
GREY  = "#6C757D"


# ── load ─────────────────────────────────────────────────────────────────────
print("Loading datasets …")
D = load_all()
adm  = D["admissions"]
pts  = D["patients"]
ed   = D["ed_visits"]
lab  = D["lab_results"]
meds = D["medications"]
vit  = D["vitals"]
ra   = D["readmissions"]
dx   = D["diagnoses"]

print("Datasets loaded:")
for k, v in D.items():
    print(f"  {k:12s}: {v.shape[0]:>7,} rows  x  {v.shape[1]:>2} cols")


# ════════════════════════════════════════════════════════════════════════════
#  FIGURE 1 – Patient Demographics
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Figure 1 – Patient Demographics Overview", fontsize=14, fontweight="bold", y=1.01)

# 1a Age distribution
ax = axes[0, 0]
pts["age"].dropna().hist(bins=20, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Age Distribution")
ax.set_xlabel("Age (years)")
ax.set_ylabel("Count")
ax.axvline(pts["age"].median(), color=RED, linestyle="--", label=f"Median {pts['age'].median():.0f} yrs")
ax.legend()

# 1b Gender
ax = axes[0, 1]
gc = pts["gender"].value_counts()
ax.pie(gc, labels=gc.index, autopct="%1.1f%%", startangle=90,
       colors=[BLUE, "#A8C8E8", "#5499C7"])
ax.set_title("Gender Split")

# 1c Ethnicity
ax = axes[0, 2]
ec = pts["ethnicity"].value_counts().head(6)
ec.plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Top Ethnicities")
ax.set_xlabel("Patients")
ax.invert_yaxis()

# 1d Insurance
ax = axes[1, 0]
ic = pts["insurance_type"].value_counts()
ic.plot(kind="bar", ax=ax, color=sns.color_palette("Blues_d", len(ic)))
ax.set_title("Insurance Type")
ax.set_xlabel("")
ax.set_ylabel("Count")
plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

# 1e Comorbidity distribution
ax = axes[1, 1]
pts["charlson_comorbidity_index"].value_counts().sort_index().plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("Charlson Comorbidity Index")
ax.set_xlabel("Score")
ax.set_ylabel("Count")

# 1f Smoking vs Alcohol
ax = axes[1, 2]
cross = pd.crosstab(pts["smoking_status"], pts["alcohol_use"])
cross.plot(kind="bar", ax=ax, colormap="Blues")
ax.set_title("Smoking Status vs Alcohol Use")
ax.set_xlabel("")
plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")
ax.legend(title="Alcohol")

plt.tight_layout()
fig.savefig(OUT / "eda_fig1_demographics.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Figure 1 saved")


# ════════════════════════════════════════════════════════════════════════════
#  FIGURE 2 – Admissions Analysis
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Figure 2 – Admissions Analysis", fontsize=14, fontweight="bold", y=1.01)

# 2a Admissions by type
ax = axes[0, 0]
adm["admission_type"].value_counts().plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("Admissions by Type")
ax.set_xlabel("")
plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

# 2b Length of Stay
ax = axes[0, 1]
los = adm["length_of_stay_days"].clip(0, 30)
los.hist(bins=25, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Length of Stay (days, clipped at 30)")
ax.axvline(los.median(), color=RED, linestyle="--", label=f"Median {los.median():.1f}d")
ax.legend()

# 2c Hospital
ax = axes[0, 2]
adm["hospital"].value_counts().plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Admissions by Hospital")
ax.invert_yaxis()

# 2d Admissions over time
ax = axes[1, 0]
adm.set_index("admission_date")["admission_id"].resample("M").count().plot(ax=ax, color=BLUE)
ax.set_title("Monthly Admissions Trend")
ax.set_xlabel("Month")
ax.set_ylabel("Count")

# 2e Readmission rate by admission type
ax = axes[1, 1]
ra_rate = adm.groupby("admission_type")["readmitted_within_30d"].mean().sort_values() * 100
ra_rate.plot(kind="barh", ax=ax, color=[RED if v > ra_rate.mean() else BLUE for v in ra_rate])
ax.set_title("30-Day Readmission Rate by Type (%)")
ax.axvline(ra_rate.mean(), color=GREY, linestyle="--")

# 2f ICU utilisation
ax = axes[1, 2]
icu = adm.groupby("hospital")["icu_admitted"].mean() * 100
icu.sort_values().plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("ICU Admission Rate by Hospital (%)")
ax.invert_yaxis()

plt.tight_layout()
fig.savefig(OUT / "eda_fig2_admissions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Figure 2 saved")


# ════════════════════════════════════════════════════════════════════════════
#  FIGURE 3 – ED Visit Patterns
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Figure 3 – Emergency Department Visit Patterns", fontsize=14, fontweight="bold", y=1.01)

# 3a Arrivals by hour
ax = axes[0, 0]
ed["hour_of_arrival"].value_counts().sort_index().plot(kind="bar", ax=ax, color=BLUE, width=0.8)
ax.set_title("ED Arrivals by Hour of Day")
ax.set_xlabel("Hour (0-23)")
ax.set_ylabel("Count")

# 3b Day of week
ax = axes[0, 1]
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
day_counts = ed["day_of_week"].value_counts().reindex(dow_order)
day_counts.plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("ED Arrivals by Day of Week")
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

# 3c Triage level
ax = axes[0, 2]
tl = ed["triage_level"].value_counts().sort_index()
colors_t = [GREEN, BLUE, "#FFC107", "#FF7F0E", RED][:len(tl)]
tl.plot(kind="bar", ax=ax, color=colors_t)
ax.set_title("Triage Level Distribution")
ax.set_xlabel("Triage Level (1=most urgent)")

# 3d Season
ax = axes[1, 0]
ed["season"].value_counts().plot(kind="pie", ax=ax, autopct="%1.1f%%",
    colors=[BLUE, GREEN, "#FFC107", RED])
ax.set_title("ED Visits by Season")
ax.set_ylabel("")

# 3e Wait time distribution
ax = axes[1, 1]
ed["wait_time_minutes"].clip(0, 300).hist(bins=30, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Wait Time Distribution (min)")
ax.axvline(ed["wait_time_minutes"].median(), color=RED, linestyle="--",
           label=f"Median {ed['wait_time_minutes'].median():.0f} min")
ax.legend()

# 3f Disposition
ax = axes[1, 2]
ed["disposition"].value_counts().head(6).plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Top ED Dispositions")
ax.invert_yaxis()

plt.tight_layout()
fig.savefig(OUT / "eda_fig3_ed_visits.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Figure 3 saved")


# ════════════════════════════════════════════════════════════════════════════
#  FIGURE 4 – Vitals & Lab Results Snapshot
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Figure 4 – Vitals & Lab Results Snapshot", fontsize=14, fontweight="bold", y=1.01)

# 4a Systolic BP
ax = axes[0, 0]
vit["systolic_bp"].dropna().clip(60, 220).hist(bins=30, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Systolic Blood Pressure")
ax.axvline(120, color=GREEN, linestyle="--", label="Normal (<120)")
ax.axvline(140, color=RED,   linestyle="--", label="High (>140)")
ax.legend(fontsize=8)

# 4b Heart rate
ax = axes[0, 1]
vit["heart_rate"].dropna().clip(30, 180).hist(bins=30, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("Heart Rate (bpm)")
ax.axvline(60,  color=GREEN, linestyle="--", label="60 bpm")
ax.axvline(100, color=RED,   linestyle="--", label="100 bpm")
ax.legend(fontsize=8)

# 4c SpO2
ax = axes[0, 2]
vit["spo2_percent"].dropna().clip(80, 100).hist(bins=20, ax=ax, color=BLUE, edgecolor="white")
ax.set_title("SpO₂ (%)")
ax.axvline(94, color=RED, linestyle="--", label="Concern (<94%)")
ax.legend(fontsize=8)

# 4d NEWS2 score distribution
ax = axes[1, 0]
vit["news2_score"].dropna().value_counts().sort_index().plot(kind="bar", ax=ax, color=BLUE)
ax.set_title("NEWS2 Score Distribution")
ax.set_xlabel("NEWS2 Score")

# 4e Top lab tests by volume
ax = axes[1, 1]
top_labs = lab["test_name"].value_counts().head(8)
top_labs.plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Top Lab Tests by Volume")
ax.invert_yaxis()

# 4f Lab abnormality flags
ax = axes[1, 2]
flag_counts = lab["flag"].value_counts()
ax.pie(flag_counts, labels=flag_counts.index, autopct="%1.1f%%",
       colors=[GREEN, RED, "#FFC107", GREY])
ax.set_title("Lab Result Flags")

plt.tight_layout()
fig.savefig(OUT / "eda_fig4_vitals_labs.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Figure 4 saved")


# ════════════════════════════════════════════════════════════════════════════
#  FIGURE 5 – Readmissions & Risk Factors
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Figure 5 – Readmissions & Risk Factors", fontsize=14, fontweight="bold", y=1.01)

# 5a Days to readmission
ax = axes[0, 0]
ra["days_to_readmission"].clip(0, 30).hist(bins=30, ax=ax, color=RED, edgecolor="white")
ax.set_title("Days to Readmission (within 30d)")
ax.set_xlabel("Days")

# 5b Readmission type
ax = axes[0, 1]
ra["readmission_type"].value_counts().plot(kind="bar", ax=ax, color=RED)
ax.set_title("Readmission Type")
plt.setp(ax.xaxis.get_majorticklabels(), rotation=25, ha="right")

# 5c Readmission rate by comorbidity score
ax = axes[0, 2]
merged = adm.merge(pts[["patient_id","charlson_comorbidity_index"]], on="patient_id", how="left")
cci_ra = merged.groupby("charlson_comorbidity_index")["readmitted_within_30d"].mean() * 100
cci_ra.plot(kind="bar", ax=ax, color=RED)
ax.set_title("Readmission Rate by CCI (%)")
ax.set_xlabel("Charlson Comorbidity Index")

# 5d Readmission rate by age band
ax = axes[1, 0]
merged2 = adm.merge(pts[["patient_id","age"]], on="patient_id", how="left")
merged2["age_band"] = pd.cut(merged2["age"], bins=[0,30,50,65,80,120],
                              labels=["<30","30-49","50-64","65-79","80+"])
age_ra = merged2.groupby("age_band", observed=True)["readmitted_within_30d"].mean() * 100
age_ra.plot(kind="bar", ax=ax, color=RED)
ax.set_title("Readmission Rate by Age Band (%)")
ax.set_xlabel("")

# 5e Top readmission reasons
ax = axes[1, 1]
ra["readmission_reason"].value_counts().head(8).plot(kind="barh", ax=ax, color=RED)
ax.set_title("Top Readmission Reasons")
ax.invert_yaxis()

# 5f Comorbidity prevalence
ax = axes[1, 2]
comorbid_cols = ["has_diabetes","has_hypertension","has_heart_disease",
                 "has_copd","has_ckd","has_depression","has_obesity","has_cancer"]
prev = pts[comorbid_cols].mean() * 100
prev.index = [c.replace("has_","").replace("_"," ").title() for c in prev.index]
prev.sort_values().plot(kind="barh", ax=ax, color=BLUE)
ax.set_title("Comorbidity Prevalence (%)")

plt.tight_layout()
fig.savefig(OUT / "eda_fig5_readmissions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  ✓ Figure 5 saved")


# ════════════════════════════════════════════════════════════════════════════
#  PRINT SUMMARY STATS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  EDA SUMMARY STATISTICS")
print("="*60)

overall_ra_rate = adm["readmitted_within_30d"].mean() * 100
print(f"\n  Total patients          : {len(pts):,}")
print(f"  Total admissions        : {len(adm):,}")
print(f"  Total ED visits         : {len(ed):,}")
print(f"  Total lab results       : {len(lab):,}")
print(f"  Total medications       : {len(meds):,}")
print(f"  Total vitals records    : {len(vit):,}")
print(f"  Total readmissions      : {len(ra):,}")
print(f"\n  Overall 30-d readmission rate : {overall_ra_rate:.1f}%")
print(f"  Median length of stay         : {adm['length_of_stay_days'].median():.1f} days")
print(f"  Mean age                      : {pts['age'].mean():.1f} years")
print(f"  Median wait time (ED)         : {ed['wait_time_minutes'].median():.0f} min")
print(f"  ICU admission rate            : {adm['icu_admitted'].mean()*100:.1f}%")
print(f"\n  EDA figures saved to: reports/")
print("="*60)
