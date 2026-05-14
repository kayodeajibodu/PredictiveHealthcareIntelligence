"""
evaluate_models.py
==================
Generates evaluation plots for all three models.
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, json, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from pathlib import Path
from sklearn.metrics import (roc_curve, roc_auc_score, confusion_matrix,
                              precision_recall_curve, mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

DATA   = Path("data")
OUT   = Path("models")
RPTS  = Path("reports"); RPTS.mkdir(exist_ok=True)
BLUE  = "#1A6FB5"; RED = "#D94F3D"; GREEN = "#2CA25F"; AMBER = "#F4A61D"

# ── reload features & models ─────────────────────────────────────────────
rf_feat = pd.read_csv(OUT / "readmission_features.csv")
pr_feat = pd.read_csv(OUT / "patient_risk_features.csv")
ed_feat = pd.read_csv(OUT / "ed_demand_features.csv")

with open(OUT / "model_results.json") as f:
    metrics = json.load(f)

xgb     = joblib.load(OUT / "model_readmission.pkl")
rf_mod  = joblib.load(OUT / "model_patient_risk.pkl")
gbr     = joblib.load(OUT / "model_ed_demand.pkl")

# Save feature importances
if hasattr(xgb.named_steps['clf'], 'feature_importances_'):
    ra_fi = pd.DataFrame({
        "feature": RA_FEATS,
        "importance": xgb.named_steps['clf'].feature_importances_
    }).sort_values("importance", ascending=False)
    ra_fi.to_csv(OUT / "readmission_feat_importance.csv", index=False)

if hasattr(rf_mod.named_steps['clf'], 'feature_importances_'):
    pr_fi = pd.DataFrame({
        "feature": PR_FEATS,
        "importance": rf_mod.named_steps['clf'].feature_importances_
    }).sort_values("importance", ascending=False)
    pr_fi.to_csv(OUT / "patient_risk_feat_importance.csv", index=False)

if hasattr(gbr.named_steps['reg'], 'feature_importances_'):
    ed_fi = pd.DataFrame({
        "feature": ED_FEATS,
        "importance": gbr.named_steps['reg'].feature_importances_
    }).sort_values("importance", ascending=False)
    ed_fi.to_csv(OUT / "ed_demand_feat_importance.csv", index=False)

# ── rebuild test splits (same seeds) ────────────────────────────────────
RA_FEATS = metrics["readmission"]["feature_cols"]
X_ra = rf_feat[RA_FEATS].fillna(0)
y_ra = rf_feat["readmitted_within_30d"].fillna(0).astype(int)
_, X_ra_te, _, y_ra_te = train_test_split(X_ra, y_ra, test_size=0.2, random_state=42, stratify=y_ra)
y_ra_prob = xgb.predict_proba(X_ra_te)[:,1]

# Save readmission predictions
ra_preds = pd.DataFrame({
    "readmitted_within_30d": y_ra_te,
    "ra_risk_score": y_ra_prob
})
ra_preds["ra_risk_label"] = pd.cut(ra_preds["ra_risk_score"], 
                                   bins=[0, 0.2, 0.35, 0.5, 1], 
                                   labels=["Low", "Moderate", "High", "Very High"])
ra_preds.to_csv(OUT / "readmission_predictions.csv", index=False)

PR_FEATS = metrics["patient_risk"]["feature_cols"]
pr_feat_split = pr_feat.fillna(0)
yp = pr_feat_split["high_risk_patient"].astype(int)
_, pr_feat_te, _, yp_te = train_test_split(pr_feat_split, yp, test_size=0.2, random_state=42, stratify=yp)
Xp_te = pr_feat_te[PR_FEATS]
yp_prob = rf_mod.predict_proba(Xp_te)[:,1]

# Save patient risk predictions
pr_preds = pd.DataFrame({
    "patient_id": pr_feat_te["patient_id"],
    "high_risk_patient": yp_te,
    "pr_risk_score": yp_prob,
    "charlson_comorbidity_index": pr_feat_te["charlson_comorbidity_index"]
})
pr_preds["pr_risk_label"] = pd.cut(pr_preds["pr_risk_score"], 
                                   bins=[0, 0.33, 0.66, 1], 
                                   labels=["Low", "Moderate", "High"])
pr_preds.to_csv(OUT / "patient_risk_predictions.csv", index=False)

ED_FEATS = metrics["ed_demand"]["feature_cols"]
Xe = ed_feat[ED_FEATS].fillna(0)
ye = ed_feat["visit_count"].astype(float)
_, Xe_te, _, ye_te = train_test_split(Xe, ye, test_size=0.2, random_state=42)
ye_pred = gbr.predict(Xe_te)

# Save ed demand predictions
ed_preds = pd.DataFrame({
    "visit_count": ye_te,
    "ed_predicted": ye_pred
})
ed_preds.to_csv(OUT / "ed_demand_predictions.csv", index=False)


# ════════════════════════════════════════════════════════════
#  FIGURE A – Readmission Model Evaluation (2x3)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Figure A – Readmission Risk Model Evaluation", fontsize=13, fontweight="bold")

# A1 ROC Curve
ax = axes[0,0]
fpr, tpr, _ = roc_curve(y_ra_te, y_ra_prob)
auc = roc_auc_score(y_ra_te, y_ra_prob)
ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"AUC = {auc:.3f}")
ax.plot([0,1],[0,1],"--", color="grey", lw=1)
ax.fill_between(fpr, tpr, alpha=0.15, color=BLUE)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve"); ax.legend(); ax.set_xlim(0,1); ax.set_ylim(0,1)

# A2 Precision-Recall
ax = axes[0,1]
prec, rec, _ = precision_recall_curve(y_ra_te, y_ra_prob)
ax.plot(rec, prec, color=RED, lw=2)
ax.fill_between(rec, prec, alpha=0.15, color=RED)
ax.axhline(y_ra_te.mean(), color="grey", linestyle="--", label=f"Baseline {y_ra_te.mean():.2f}")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve"); ax.legend()

# A3 Confusion Matrix
ax = axes[0,2]
y_ra_pred = (y_ra_prob >= 0.35).astype(int)
cm = confusion_matrix(y_ra_te, y_ra_pred)
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Not Readmitted","Readmitted"])
ax.set_yticklabels(["Not Readmitted","Readmitted"])
for r in range(2):
    for c in range(2):
        ax.text(c, r, str(cm[r,c]), ha="center", va="center",
                color="white" if cm[r,c] > cm.max()/2 else "black", fontsize=14)
ax.set_title("Confusion Matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.colorbar(im, ax=ax)

# A4 Risk score distribution
ax = axes[1,0]
ra_preds = pd.read_csv(OUT/"readmission_predictions.csv")
bins = np.linspace(0,1,30)
ax.hist(ra_preds.loc[ra_preds["readmitted_within_30d"]==0,"ra_risk_score"].dropna(),
        bins=bins, alpha=0.6, color=BLUE, label="Not Readmitted", density=True)
ax.hist(ra_preds.loc[ra_preds["readmitted_within_30d"]==1,"ra_risk_score"].dropna(),
        bins=bins, alpha=0.6, color=RED, label="Readmitted", density=True)
ax.axvline(0.35, color="black", linestyle="--", label="Threshold 0.35")
ax.set_title("Risk Score Distribution"); ax.set_xlabel("Predicted Risk"); ax.legend()

# A5 Feature Importance
ax = axes[1,1]
fi_path = OUT/"readmission_feat_importance.csv"
if fi_path.exists():
    fi = pd.read_csv(fi_path).head(10)
    ax.barh(fi["feature"][::-1], fi["importance"][::-1], color=BLUE)
    ax.set_title("Top 10 Feature Importances"); ax.set_xlabel("Importance Score")
else:
    ax.text(0.5, 0.5, "Feature importances\nnot available\n(best model may not\nsupport them)",
            ha="center", va="center", transform=ax.transAxes, fontsize=12)
    ax.set_title("Feature Importances (N/A)")

# A6 Risk tier breakdown
ax = axes[1,2]
tier_counts = ra_preds["ra_risk_label"].value_counts().reindex(["Low","Moderate","High","Very High"])
colors = [GREEN, AMBER, "#FF7F0E", RED]
bars = ax.bar(tier_counts.index, tier_counts.values, color=colors)
ax.set_title("Patients by Risk Tier"); ax.set_ylabel("Count")
for bar, v in zip(bars, tier_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
            str(v), ha="center", fontsize=10)

plt.tight_layout()
fig.savefig(RPTS/"eval_fig_A_readmission.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print("✓ Figure A saved (Readmission Model)")


# ════════════════════════════════════════════════════════════
#  FIGURE B – Patient Risk Score Model (2x3)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Figure B – Patient Risk Score Model Evaluation", fontsize=13, fontweight="bold")

# B1 ROC
ax = axes[0,0]
fpr2, tpr2, _ = roc_curve(yp_te, yp_prob)
auc2 = roc_auc_score(yp_te, yp_prob)
ax.plot(fpr2, tpr2, color=BLUE, lw=2, label=f"AUC = {auc2:.3f}")
ax.plot([0,1],[0,1],"--",color="grey",lw=1)
ax.fill_between(fpr2, tpr2, alpha=0.15, color=BLUE)
ax.set_title("ROC Curve"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend()

# B2 Risk Score by Tier
ax = axes[0,1]
pr_preds = pd.read_csv(OUT/"patient_risk_predictions.csv")
tier_order = ["Low","Moderate","High"]
tier_c = [GREEN, AMBER, RED]
tc = pr_preds["pr_risk_label"].value_counts().reindex(tier_order).fillna(0)
bars = ax.bar(tc.index, tc.values, color=tier_c)
ax.set_title("Patient Distribution by Risk Tier"); ax.set_ylabel("Patients")
for bar, v in zip(bars, tc.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
            f"{int(v)}", ha="center", fontsize=10)

# B3 Risk Score vs CCI
ax = axes[0,2]
ax.scatter(pr_preds["charlson_comorbidity_index"], pr_preds["pr_risk_score"] * 100,
           alpha=0.3, color=BLUE, s=8)
ax.set_title("Risk Score vs Charlson Index")
ax.set_xlabel("Charlson Comorbidity Index"); ax.set_ylabel("Risk Score (0-100)")

# B4 Feature Importance
ax = axes[1,0]
fi2_path = OUT/"patient_risk_feat_importance.csv"
if fi2_path.exists():
    fi2 = pd.read_csv(fi2_path).head(10)
    ax.barh(fi2["feature"][::-1], fi2["importance"][::-1], color=GREEN)
    ax.set_title("Top 10 Feature Importances"); ax.set_xlabel("Importance")
else:
    ax.text(0.5, 0.5, "Feature importances\nnot available\n(best model may not\nsupport them)",
            ha="center", va="center", transform=ax.transAxes, fontsize=12)
    ax.set_title("Feature Importances (N/A)")

# B5 Risk by comorbidity count
ax = axes[1,1]
cci_risk = pr_preds.groupby("charlson_comorbidity_index")["pr_risk_score"].mean()
ax.plot(cci_risk.index, cci_risk.values, marker="o", color=RED, lw=2)
ax.fill_between(cci_risk.index, cci_risk.values, alpha=0.2, color=RED)
ax.set_title("Avg Risk Score by CCI"); ax.set_xlabel("CCI Score"); ax.set_ylabel("Mean Risk Score")

# B6 High-risk by hospital
ax = axes[1,2]
pts_full = pd.read_csv(DATA/"patients.csv",usecols=["patient_id","primary_hospital"])
pr_h = pr_preds.merge(pts_full, on="patient_id", how="left")
hosp_risk = pr_h.groupby("primary_hospital")["high_risk_patient"].mean().mul(100).sort_values()
ax.barh(hosp_risk.index, hosp_risk.values, color=BLUE)
ax.set_title("High-Risk Patient Rate by Hospital (%)"); ax.set_xlabel("%")

plt.tight_layout()
fig.savefig(RPTS/"eval_fig_B_patient_risk.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print("✓ Figure B saved (Patient Risk Model)")


# ════════════════════════════════════════════════════════════
#  FIGURE C – ED Demand Forecast (2x3)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
fig.suptitle("Figure C – ED Demand Forecast Model Evaluation", fontsize=13, fontweight="bold")

# C1 Actual vs Predicted scatter
ax = axes[0,0]
ax.scatter(ye_te, ye_pred, alpha=0.4, color=BLUE, s=15)
lim = max(ye_te.max(), ye_pred.max()) + 1
ax.plot([0,lim],[0,lim],"--",color=RED, label="Perfect prediction")
ax.set_title(f"Actual vs Predicted (R²={r2_score(ye_te,ye_pred):.3f})")
ax.set_xlabel("Actual Visits"); ax.set_ylabel("Predicted Visits"); ax.legend()

# C2 Residual distribution
ax = axes[0,1]
resid = ye_pred - ye_te
ax.hist(resid, bins=25, color=BLUE, edgecolor="white")
ax.axvline(0, color=RED, linestyle="--")
ax.set_title(f"Residuals  MAE={mean_absolute_error(ye_te,ye_pred):.3f}")
ax.set_xlabel("Prediction Error"); ax.set_ylabel("Count")

# C3 Residuals by predicted range
ax = axes[0,2]
ed_preds = pd.read_csv(OUT/"ed_demand_predictions.csv")
resid = ed_preds["ed_predicted"] - ed_preds["visit_count"]
abs_resid = np.abs(resid)
colors = [BLUE if r < 0.5 else AMBER if r < 1 else RED for r in abs_resid]
ax.scatter(ed_preds["ed_predicted"], resid, alpha=0.4, s=8, c=colors)
ax.axhline(0, color="black", linestyle="--", lw=1)
ax.set_title("Residuals by Predicted Value")
ax.set_xlabel("Predicted Visits"); ax.set_ylabel("Residual (Predicted - Actual)")

# C4 Prediction error quantiles
ax = axes[1,0]
error_pct = np.abs(ed_preds["ed_predicted"] - ed_preds["visit_count"]) / (ed_preds["visit_count"] + 1) * 100
quantiles = [0, 25, 50, 75, 90, 100]
q_vals = [np.percentile(error_pct, q) for q in quantiles]
colors_q = [GREEN, AMBER, AMBER, RED, RED]
ax.bar(range(len(quantiles)-1), q_vals[1:], color=colors_q)
ax.set_xticks(range(len(quantiles)-1))
ax.set_xticklabels([f"{quantiles[i]}-{quantiles[i+1]}th" for i in range(len(quantiles)-1)], rotation=45, ha="right")
ax.set_title("Prediction Error by Percentile")
ax.set_ylabel("% Error")

# C5 Prediction error histogram
ax = axes[1,1]
error_abs = np.abs(ed_preds["ed_predicted"] - ed_preds["visit_count"])
ax.hist(error_abs, bins=20, color=BLUE, edgecolor="white")
ax.axvline(error_abs.mean(), color=RED, linestyle="--", label=f"Mean: {error_abs.mean():.2f}")
ax.set_title("Absolute Prediction Errors")
ax.set_xlabel("Absolute Error"); ax.set_ylabel("Frequency")
ax.legend()

# C6 Feature importance
ax = axes[1,2]
if hasattr(gbr.named_steps['reg'], 'feature_importances_'):
    fi3 = pd.DataFrame({"feature": ED_FEATS, "importance": gbr.named_steps['reg'].feature_importances_}).sort_values("importance")
    ax.barh(fi3["feature"], fi3["importance"], color=GREEN)
else:
    ax.text(0.5, 0.5, "Feature importances\nnot available", ha="center", va="center", transform=ax.transAxes)
ax.set_title("Feature Importances (ED Forecast)"); ax.set_xlabel("Importance")

plt.tight_layout()
fig.savefig(RPTS/"eval_fig_C_ed_demand.png", dpi=110, bbox_inches="tight")
plt.close(fig)
print("✓ Figure C saved (ED Demand Model)")

print(f"\nAll evaluation figures saved to reports/")
