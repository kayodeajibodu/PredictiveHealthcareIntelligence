# MHN Predictive Healthcare Intelligence Platform

A full end-to-end predictive analytics application for hospital network management.

## Project Structure

```
healthcare_intel/
├── data/                       # Raw CSV datasets (mini samples)
├── models/                     # Generated datasets, trained models, metrics
│   ├── patients_synth.csv
│   ├── admissions_synth.csv
│   ├── ed_visits_synth.csv
│   ├── readmission_features.csv
│   ├── patient_risk_features.csv
│   ├── ed_demand_features.csv
│   ├── model_readmission.pkl   ← GBM Readmission classifier
│   ├── model_patient_risk.pkl  ← RF Patient risk classifier
│   ├── model_ed_demand.pkl     ← GBR ED demand regressor
│   └── model_metrics.json
├── reports/                    # EDA charts (PNG)
├── dashboard/
│   └── app.py                  ← Streamlit application
├── utils/
│   └── data_loader.py          ← Data loading utilities
├── eda.py                      ← Exploratory data analysis
├── train_models.py             ← Model training pipeline
├── run_dashboard.sh            ← One-click launcher
└── requirements.txt
```

## Quick Start
cd healthcare_intel
```bash
# Install dependencies
pip install -r requirements.txt


python train_models.py

# start mlflow 

mlflow ui --backend-store-uri models/mlruns --port 5000

# Launch the dashboard
streamlit run dashboard/app.py
# or
bash run_dashboard.sh
```

## Features

### 📊 Executive Overview
- Network-wide KPI dashboard (readmission rate, ICU rate, LOS)
- Monthly admissions trend
- Readmission rate by hospital
- Comorbidity prevalence, insurance mix, admission types
- Predictive model summary cards

### 🔴 Readmission Risk Predictor
- Form-based individual patient risk calculation
- Risk gauge with probability display
- Automatic risk factor detection table
- Tiered clinical recommendations (High / Medium / Low)
- Population-level risk distribution charts

### 🟠 Patient Risk Stratification
- Whole-population risk scoring via Random Forest
- Three-tier stratification (Low / Medium / High)
- Risk by hospital, Charlson Index, and age band
- High-risk watch list with top 25 patients
- Individual patient lookup by ID

### 🔵 ED Demand Forecasting
- Up to 60-day daily visit forecast per hospital
- 7-rolling-average, lag-7, lag-14 features
- Seasonal demand heatmap (year × month)
- Day-of-week pattern chart
- Forecast table with ±12% confidence intervals

### ⚙️ Model Performance
- ROC curves for classification models
- Feature importance charts for all 3 models
- Actual vs predicted scatter for ED model
- Residual distribution
- Cross-validated metrics summary table

## Models

| Model | Algorithm | Metric | Score |
|-------|-----------|--------|-------|
| Readmission Risk | Gradient Boosting | AUC-ROC | ~0.59 |
| Patient Risk Score | Random Forest | AUC-ROC | ~0.97 |
| ED Demand Forecast | GBR Regressor | R² | ~0.72 |

## Data

- **3,000** synthetic patients based on real schema from MHN data files
- **5,000** admissions with realistic distributions
- **500K+** ED visits across 8 hospitals (3 years, 2022–2024)
- All data generated from actual schema and sample rows in provided CSV files
