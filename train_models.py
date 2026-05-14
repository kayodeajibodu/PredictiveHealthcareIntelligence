"""
train_models.py
===============
Trains & compares models for all 3 prediction tasks using:
  - Logistic Regression  (baseline)
  - Random Forest        (ensemble)

Also integrates:
  - MLflow experiment tracking
  - Sentinel (model monitoring) analysis
  - Full model_metrics.json export

Run:  python3 train_models.py
"""
import warnings, json, os, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# ── scikit-learn ──────────────────────────────────────────────
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, KFold)
from sklearn.linear_model  import LogisticRegression
from sklearn.ensemble      import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model  import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline      import Pipeline
from sklearn.impute        import SimpleImputer
from sklearn.metrics       import (
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
    f1_score, precision_score, recall_score, accuracy_score
)

# ── Statsmodels / ARIMA ──────────────────────────────────────────
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ── XGBoost ───────────────────────────────────────────────────
import xgboost as xgb

# ── MLflow ────────────────────────────────────────────────────
import mlflow
import mlflow.sklearn

# ── paths ─────────────────────────────────────────────────────
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)
import joblib

MLFLOW_URI = (Path(MODELS) / "mlruns").resolve().as_uri()
mlflow.set_tracking_uri(MLFLOW_URI)

metrics_log   = {}   # final JSON export
sentinel_log  = {}   # sentinel / model-monitoring results

def banner(title, width=62):
    print(f"\n{'═'*width}\n  {title}\n{'═'*width}")

def sub(msg):
    print(f"  ▶  {msg}")

def ok(msg):
    print(f"  ✓  {msg}")


# ══════════════════════════════════════════════════════════════
#  HELPER: SENTINEL ANALYSIS
#  Monitors data drift, class imbalance, prediction distribution,
#  and flags potential deployment issues.
# ══════════════════════════════════════════════════════════════
def sentinel_analysis(name, X_train, X_test, y_train, y_test,
                       y_prob, y_pred, feat_names):
    """
    Runs model-monitoring / sentinel checks and returns a dict of findings.
    Checks:
      1. Class imbalance ratio
      2. Feature drift (train vs test mean shift)
      3. Prediction confidence calibration
      4. High-confidence error rate (overconfident wrong predictions)
      5. Low-confidence rate (model uncertainty)
      6. Coverage (how many predictions are above decision threshold)
    """
    results = {}

    # 1. Class imbalance
    pos_rate = y_train.mean()
    imbalance_ratio = (1 - pos_rate) / pos_rate if pos_rate > 0 else float("inf")
    results["class_imbalance_ratio"] = round(imbalance_ratio, 2)
    results["positive_rate_train_pct"] = round(pos_rate * 100, 2)
    if imbalance_ratio > 5:
        results["imbalance_alert"] = "⚠️  High imbalance — consider SMOTE or class_weight"
    else:
        results["imbalance_alert"] = "✅ Acceptable class balance"

    # 2. Feature drift — mean shift between train and test
    Xtr = pd.DataFrame(X_train, columns=feat_names)
    Xte = pd.DataFrame(X_test,  columns=feat_names)
    drift = ((Xte.mean() - Xtr.mean()) / (Xtr.std().replace(0, 1))).abs()
    drifted_features = drift[drift > 0.30].sort_values(ascending=False)
    results["drifted_features_count"] = len(drifted_features)
    results["top_drift_features"] = drifted_features.head(5).index.tolist()
    results["max_drift_score"] = round(float(drift.max()), 4)
    if len(drifted_features) > 5:
        results["drift_alert"] = f"⚠️  {len(drifted_features)} features show distribution drift > 0.30 σ"
    else:
        results["drift_alert"] = "✅ Feature distributions stable"

    # 3. Prediction confidence distribution
    high_conf = (y_prob >= 0.80).mean()
    low_conf  = (y_prob <= 0.20).mean()
    mid_conf  = 1 - high_conf - low_conf
    results["high_confidence_pct"] = round(high_conf * 100, 2)
    results["low_confidence_pct"]  = round(low_conf  * 100, 2)
    results["mid_confidence_pct"]  = round(mid_conf  * 100, 2)

    # 4. High-confidence errors (model is very sure but very wrong)
    high_conf_mask = y_prob >= 0.70
    if high_conf_mask.sum() > 0:
        hce = (y_pred[high_conf_mask] != y_test.values[high_conf_mask]).mean()
        results["high_confidence_error_rate"] = round(hce * 100, 2)
        if hce > 0.15:
            results["calibration_alert"] = f"⚠️  {hce*100:.1f}% error rate among high-confidence predictions"
        else:
            results["calibration_alert"] = "✅ Calibration looks good"
    else:
        results["high_confidence_error_rate"] = 0
        results["calibration_alert"] = "✅ No high-confidence predictions to assess"

    # 5. Fairness proxy — performance by age quartile (if age in features)
    if "age" in feat_names:
        age_vals = Xte["age"]
        age_q    = pd.qcut(age_vals, q=4, labels=["Q1","Q2","Q3","Q4"])
        fair = {}
        for q in ["Q1","Q2","Q3","Q4"]:
            mask = (age_q == q).values
            if mask.sum() > 5:
                fair[q] = round(roc_auc_score(
                    y_test.values[mask], y_prob[mask]
                ) if len(np.unique(y_test.values[mask])) > 1 else 0.5, 4)
        results["fairness_auc_by_age_quartile"] = fair
        auc_gap = max(fair.values()) - min(fair.values()) if fair else 0
        results["fairness_auc_gap"] = round(auc_gap, 4)
        if auc_gap > 0.10:
            results["fairness_alert"] = f"⚠️  AUC gap of {auc_gap:.3f} across age groups — review equity"
        else:
            results["fairness_alert"] = "✅ Consistent performance across age groups"

    # 6. Overall sentinel status
    alerts = [v for v in results.values() if isinstance(v, str) and v.startswith("⚠️")]
    results["sentinel_status"] = "ALERT" if alerts else "PASS"
    results["sentinel_alerts"]  = alerts
    results["checked_at"]       = datetime.now().isoformat()

    return results


def data_imbalance_analysis(y, task_type="classification"):
    """
    Analyzes dataset imbalance and returns severity assessment.
    For classification: class imbalance ratio
    For regression: target distribution skewness, outliers
    """
    results = {}
    
    if task_type == "classification":
        unique_counts = pd.Series(y).value_counts().sort_values()
        results["unique_classes"] = len(unique_counts)
        results["class_distribution"] = unique_counts.to_dict()
        
        if len(unique_counts) >= 2:
            majority_count = unique_counts.iloc[-1]
            minority_count = unique_counts.iloc[0]
            imbalance_ratio = majority_count / minority_count
            results["imbalance_ratio"] = round(imbalance_ratio, 2)
            results["minority_class_pct"] = round((minority_count / len(y)) * 100, 2)
            results["majority_class_pct"] = round((majority_count / len(y)) * 100, 2)
            
            if imbalance_ratio > 10:
                results["severity"] = "SEVERE"
                results["recommendation"] = "Apply SMOTE, class weights, or stratified sampling"
            elif imbalance_ratio > 3:
                results["severity"] = "MODERATE"
                results["recommendation"] = "Use class_weight='balanced' in classifier"
            else:
                results["severity"] = "MILD"
                results["recommendation"] = "No special handling required"
    
    elif task_type == "regression":
        y_arr = np.array(y)
        results["mean"] = round(float(np.mean(y_arr)), 3)
        results["median"] = round(float(np.median(y_arr)), 3)
        results["std"] = round(float(np.std(y_arr)), 3)
        results["skewness"] = round(float(pd.Series(y_arr).skew()), 3)
        results["kurtosis"] = round(float(pd.Series(y_arr).kurtosis()), 3)
        
        q1 = np.percentile(y_arr, 25)
        q3 = np.percentile(y_arr, 75)
        iqr = q3 - q1
        outlier_mask = (y_arr < q1 - 1.5*iqr) | (y_arr > q3 + 1.5*iqr)
        results["outlier_pct"] = round((outlier_mask.sum() / len(y_arr)) * 100, 2)
        
        if abs(results["skewness"]) > 1:
            results["severity"] = "HIGH_SKEW"
            results["recommendation"] = "Consider log/power transformation"
        elif results["outlier_pct"] > 5:
            results["severity"] = "HIGH_OUTLIERS"
            results["recommendation"] = "Review or trim extreme outliers"
        else:
            results["severity"] = "BALANCED"
            results["recommendation"] = "No special handling required"
    
    return results


# ══════════════════════════════════════════════════════════════
#  HELPER: COMPARE MODELS
#  Trains LR and RF, picks the winner, logs both to MLflow
# ══════════════════════════════════════════════════════════════
def compare_classifiers(experiment_name, X, y, feat_names,
                         task_label, lr_params=None, rf_params=None):
    """
    Trains Logistic Regression and Random Forest.
    Returns best model, all metrics, and feature importances.
    """
    banner(f"TASK: {task_label}")

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None
    )

    cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── default hyperparameters ───────────────────────────────
    lr_params = lr_params or {
        "C": 0.5, "max_iter": 1000, "class_weight": "balanced",
        "solver": "lbfgs", "random_state": 42
    }
    rf_params = rf_params or {
        "n_estimators": 200, "max_depth": 8,
        "min_samples_leaf": 10, "class_weight": "balanced",
        "random_state": 42, "n_jobs": -1
    }

    candidates = {
        "LogisticRegression": Pipeline([
            ("imp",   SimpleImputer(strategy="median")),
            ("scaler",StandardScaler()),
            ("clf",   LogisticRegression(**lr_params))
        ]),
        "RandomForest": Pipeline([
            ("imp",   SimpleImputer(strategy="median")),
            ("clf",   RandomForestClassifier(**rf_params))
        ]),
        "XGBoost": Pipeline([
            ("imp",   SimpleImputer(strategy="median")),
            ("clf",   xgb.XGBClassifier(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                scale_pos_weight=len(y_train)/(2*sum(y_train)),  # handle imbalance
                random_state=42, n_jobs=-1, eval_metric='auc'
            ))
        ]),
    }

    mlflow.set_experiment(experiment_name)
    results = {}

    for model_name, pipeline in candidates.items():
        sub(f"Training {model_name} ...")
        t0 = time.time()

        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.40).astype(int)

        # Core metrics
        auc   = roc_auc_score(y_test, y_prob)
        auprc = average_precision_score(y_test, y_prob)
        f1    = f1_score(y_test, y_pred, zero_division=0)
        prec  = precision_score(y_test, y_pred, zero_division=0)
        rec   = recall_score(y_test, y_pred, zero_division=0)
        acc   = accuracy_score(y_test, y_pred)
        cm    = confusion_matrix(y_test, y_pred)

        # Cross-validation
        cv_scores = cross_val_score(
            pipeline, X, y, cv=cv_outer, scoring="roc_auc"
        )
        elapsed = round(time.time() - t0, 2)

        # Feature importance
        if model_name == "RandomForest":
            fi = pd.Series(
                pipeline.named_steps["clf"].feature_importances_,
                index=feat_names
            ).sort_values(ascending=False)
        elif model_name == "XGBoost":
            fi = pd.Series(
                pipeline.named_steps["clf"].feature_importances_,
                index=feat_names
            ).sort_values(ascending=False)
        else:
            fi = pd.Series(
                np.abs(pipeline.named_steps["clf"].coef_[0]),
                index=feat_names
            ).sort_values(ascending=False)

        # MLflow logging
        with mlflow.start_run(run_name=f"{task_label}__{model_name}"):
            mlflow.log_param("model_type",      model_name)
            mlflow.log_param("task",            task_label)
            mlflow.log_param("n_train",         len(X_train))
            mlflow.log_param("n_test",          len(X_test))
            mlflow.log_param("n_features",      len(feat_names))
            mlflow.log_param("positive_rate",   round(y.mean(), 4))
            if model_name == "LogisticRegression":
                mlflow.log_param("C",           lr_params["C"])
                mlflow.log_param("solver",      lr_params["solver"])
            elif model_name == "RandomForest":
                mlflow.log_param("n_estimators",rf_params["n_estimators"])
                mlflow.log_param("max_depth",   rf_params["max_depth"])
            elif model_name == "XGBoost":
                mlflow.log_param("n_estimators", 200)
                mlflow.log_param("max_depth", 6)
                mlflow.log_param("learning_rate", 0.1)
            mlflow.log_metric("auc_roc",        round(auc,   4))
            mlflow.log_metric("auc_pr",         round(auprc, 4))
            mlflow.log_metric("f1_score",       round(f1,    4))
            mlflow.log_metric("precision",      round(prec,  4))
            mlflow.log_metric("recall",         round(rec,   4))
            mlflow.log_metric("accuracy",       round(acc,   4))
            mlflow.log_metric("cv_auc_mean",    round(float(cv_scores.mean()), 4))
            mlflow.log_metric("cv_auc_std",     round(float(cv_scores.std()),  4))
            mlflow.log_metric("train_time_sec", elapsed)
            mlflow.sklearn.log_model(pipeline, name=f"model_{model_name}")

        results[model_name] = {
            "pipeline":    pipeline,
            "auc_roc":     round(auc,   4),
            "auc_pr":      round(auprc, 4),
            "f1":          round(f1,    4),
            "precision":   round(prec,  4),
            "recall":      round(rec,   4),
            "accuracy":    round(acc,   4),
            "cv_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_auc_std":  round(float(cv_scores.std()),  4),
            "cm":          cm,
            "y_prob":      y_prob,
            "y_pred":      y_pred,
            "feature_importance": fi,
            "train_time_sec": elapsed,
        }

        print(f"     {model_name:20s}  AUC={auc:.4f}  F1={f1:.4f}  "
              f"CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}  ({elapsed}s)")

    # ── pick best by CV AUC ───────────────────────────────────
    best_name = max(results, key=lambda k: results[k]["cv_auc_mean"])
    best      = results[best_name]
    ok(f"Best model: {best_name}  (CV AUC {best['cv_auc_mean']:.4f})")

    print(f"\n  Full classification report ({best_name}):")
    print(classification_report(y_test, best["y_pred"], zero_division=0))
    
    # ── data imbalance analysis ──────────────────────────────
    imbalance_info = data_imbalance_analysis(y, "classification")
    sub(f"Class distribution: {imbalance_info['class_distribution']} | "
        f"Imbalance ratio: {imbalance_info.get('imbalance_ratio', 'N/A')} | "
        f"Severity: {imbalance_info['severity']}")
    print(f"     Recommendation: {imbalance_info['recommendation']}")

    # ── sentinel ──────────────────────────────────────────────
    sub("Running sentinel analysis ...")
    sentinel = sentinel_analysis(
        task_label, X_train, X_test,
        pd.Series(y_train), pd.Series(y_test),
        best["y_prob"], best["y_pred"], feat_names
    )
    print(f"     Sentinel status  : {sentinel['sentinel_status']}")
    for alert in sentinel["sentinel_alerts"]:
        print(f"     {alert}")
    if not sentinel["sentinel_alerts"]:
        print("     ✅ No sentinel alerts")

    return {
        "best_model_name":  best_name,
        "best_pipeline":    best["pipeline"],
        "results":          results,
        "sentinel":         sentinel,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
    }


def compare_regressors(experiment_name, X, y, feat_names, task_label):
    """
    Trains Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor.
    Returns best model + metrics.
    """
    banner(f"TASK: {task_label}")

    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42)

    candidates = {
        "RidgeRegression": Pipeline([
            ("imp",    SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg",    Ridge(alpha=0.1))
        ]),
        "RandomForestRegressor": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", RandomForestRegressor(
                n_estimators=250, max_depth=12, min_samples_leaf=3,
                min_samples_split=5, random_state=42, n_jobs=-1))
        ]),
        "GradientBoostingRegressor": Pipeline([
            ("imp",    SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg",    GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=5,
                min_samples_leaf=3, subsample=0.8, random_state=42))
        ]),
        "XGBoostRegressor": Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("reg", xgb.XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, n_jobs=-1, eval_metric='rmse'
            ))
        ]),
    }

    mlflow.set_experiment(experiment_name)
    results = {}

    for model_name, pipeline in candidates.items():
        sub(f"Training {model_name} ...")
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        y_pred_val = pipeline.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred_val)
        rmse = mean_squared_error(y_test, y_pred_val) ** 0.5
        r2   = r2_score(y_test, y_pred_val)
        mape = (np.abs((y_test - y_pred_val) / np.where(y_test==0,1,y_test))).mean()*100
        cv_r2 = cross_val_score(
            pipeline, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2"
        )
        elapsed = round(time.time()-t0, 2)

        if "RandomForest" in model_name or "GradientBoosting" in model_name or "XGBoost" in model_name:
            fi = pd.Series(
                pipeline.named_steps["reg"].feature_importances_, index=feat_names
            ).sort_values(ascending=False)
        else:
            fi = pd.Series(
                np.abs(pipeline.named_steps["reg"].coef_), index=feat_names
            ).sort_values(ascending=False)

        with mlflow.start_run(run_name=f"{task_label}__{model_name}"):
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("task",       task_label)
            mlflow.log_metric("mae",   round(mae,  3))
            mlflow.log_metric("rmse",  round(rmse, 3))
            mlflow.log_metric("r2",    round(r2,   4))
            mlflow.log_metric("mape",  round(mape, 2))
            mlflow.log_metric("cv_r2_mean", round(float(cv_r2.mean()), 4))
            mlflow.log_metric("cv_r2_std",  round(float(cv_r2.std()),  4))
            mlflow.sklearn.log_model(pipeline, name=f"model_{model_name}")

        results[model_name] = {
            "pipeline": pipeline, "mae": round(mae,3), "rmse": round(rmse,3),
            "r2": round(r2,4), "mape_pct": round(mape,2),
            "cv_r2_mean": round(float(cv_r2.mean()),4),
            "cv_r2_std":  round(float(cv_r2.std()),4),
            "feature_importance": fi, "y_pred": y_pred_val,
            "train_time_sec": elapsed,
        }
        print(f"     {model_name:25s}  MAE={mae:.2f}  R²={r2:.4f}  "
              f"CV R²={cv_r2.mean():.4f}±{cv_r2.std():.4f}  MAPE={mape:.1f}%  ({elapsed}s)")

    # ── sentinel for regression ───────────────────────────────
    best_name = max(results, key=lambda k: results[k]["r2"])
    best      = results[best_name]
    ok(f"Best model: {best_name}  (R² {best['r2']:.4f})")

    # Regression sentinel
    sentinel = {}
    residuals = y_test - best["y_pred"]
    sentinel["residual_mean"]   = round(float(residuals.mean()), 4)
    sentinel["residual_std"]    = round(float(residuals.std()), 4)
    sentinel["large_error_pct"] = round(float((np.abs(residuals) > best["mae"]*2).mean()*100), 2)
    sentinel["max_residual"]    = round(float(np.abs(residuals).max()), 2)

    # Feature drift
    Xtr_df = pd.DataFrame(X_train, columns=feat_names)
    Xte_df = pd.DataFrame(X_test,  columns=feat_names)
    drift   = ((Xte_df.mean()-Xtr_df.mean())/(Xtr_df.std().replace(0,1))).abs()
    drifted = drift[drift > 0.30]
    sentinel["drifted_features_count"] = len(drifted)
    sentinel["top_drift_features"]     = drifted.head(5).index.tolist()

    alerts = []
    if sentinel["large_error_pct"] > 20:
        alerts.append(f"⚠️  {sentinel['large_error_pct']}% predictions have error > 2×MAE")
    if sentinel["drifted_features_count"] > 3:
        alerts.append(f"⚠️  {sentinel['drifted_features_count']} features show distribution drift")
    sentinel["sentinel_status"] = "ALERT" if alerts else "PASS"
    sentinel["sentinel_alerts"] = alerts
    sentinel["checked_at"]      = datetime.now().isoformat()

    print(f"     Sentinel status  : {sentinel['sentinel_status']}")
    for a in alerts: print(f"     {a}")
    if not alerts: print("     ✅ No sentinel alerts")

    return {
        "best_model_name": best_name, "best_pipeline": best["pipeline"],
        "results": results, "sentinel": sentinel,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "data_imbalance": data_imbalance_analysis(y, "regression"),
    }


def fit_arima_ed_demand(ed_df, exog_features=None):
    """Benchmark ED demand forecast using ARIMA across hospitals."""
    t0 = time.time()
    exog_features = exog_features or ["is_holiday", "temp_proxy", "humidity_proxy", "rain_proxy"]
    y_true = []
    y_pred = []

    for hospital, grp in ed_df.groupby("hospital"):
        grp = grp.sort_values("date").reset_index(drop=True)
        if len(grp) < 21:
            continue

        split = int(len(grp) * 0.8)
        train = grp.iloc[:split]
        test = grp.iloc[split:]

        endog = train["visit_count"]
        exog_train = train[exog_features] if exog_features else None
        exog_test = test[exog_features] if exog_features else None

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                model = SARIMAX(
                    endog,
                    exog=exog_train,
                    order=(1, 1, 1),
                    seasonal_order=(1, 0, 1, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = model.fit(disp=False)
            forecast = fit.predict(
                start=len(train), end=len(train) + len(test) - 1,
                exog=exog_test,
            )
        except Exception:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                model = SARIMAX(
                    endog,
                    order=(1, 1, 1),
                    seasonal_order=(1, 0, 1, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fit = model.fit(disp=False)
            forecast = fit.predict(
                start=len(train), end=len(train) + len(test) - 1
            )

        y_true.extend(test["visit_count"].tolist())
        y_pred.extend(forecast.tolist())

    elapsed = round(time.time() - t0, 2)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mape = (np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))).mean() * 100

    return {
        "model_name": "ARIMA",
        "mae": round(mean_absolute_error(y_true, y_pred), 3),
        "rmse": round(np.sqrt(mean_squared_error(y_true, y_pred)), 3),
        "r2": round(r2_score(y_true, y_pred), 4),
        "mape_pct": round(mape, 2),
        "y_true": y_true,
        "y_pred": y_pred,
        "train_time_sec": elapsed,
        "feature_importance": pd.Series([], dtype=float),
    }

# ══════════════════════════════════════════════════════════════
#  LOAD FEATURE MATRICES
# ══════════════════════════════════════════════════════════════
banner("LOADING FEATURE MATRICES")
rf_df  = pd.read_csv(MODELS / "readmission_features.csv")
pr_df  = pd.read_csv(MODELS / "patient_risk_features.csv")
ed_df  = pd.read_csv(MODELS / "ed_demand_features.csv", parse_dates=["date"])

sub(f"Readmission features : {rf_df.shape}")
sub(f"Patient risk features: {pr_df.shape}")
sub(f"ED demand features   : {ed_df.shape}")

# NOTE: Removed "high_risk_discharge" - target leakage (known only after discharge)
RA_FEATS = [
    "age","length_of_stay_days","icu_admitted","icu_days","icu_pct_stay",
    "surgery_performed","num_procedures","is_emergency","is_male",
    "is_uninsured","smoker","charge_per_day",
    "has_diabetes","has_hypertension","has_heart_disease","has_copd",
    "has_ckd","has_depression","has_obesity","has_cancer",
    "comorbidity_count","charlson_comorbidity_index",
    "num_prior_admissions","num_prior_ed_visits","social_support_score",
    "total_charges_usd",
]
# NOTE: Removed "high_utilizer" and "icu_ever" - target leakage
# These are derived from features and the target uses the same patterns
# Keep individual comorbidity flags instead - they are patient attributes, not target-derived
PR_FEATS = [
    "age","is_male","is_uninsured","smoker",
    "has_diabetes","has_hypertension","has_heart_disease","has_copd",
    "has_ckd","has_depression","has_obesity","has_cancer",
    "charlson_comorbidity_index",
    "num_prior_admissions","num_prior_ed_visits","social_support_score",
    "total_admissions","total_icu_admits","avg_los","emergency_count",
    "avg_charges","total_ed_visits","admitted_from_ed",
    "high_acuity_ed","avg_wait_time",
]
ED_FEATS = ["dow","month","is_weekend","season_num","lag7_visits","lag14_visits","roll7_mean",
            "roll14_mean","lag7_ma_visits","is_holiday","temp_proxy","humidity_proxy","rain_proxy"]


# ══════════════════════════════════════════════════════════════
#  MODEL 1 — 30-DAY READMISSION RISK
# ══════════════════════════════════════════════════════════════
# ANTI-LEAKAGE MEASURES:
#   1. Removed "high_risk_discharge" - known only at discharge time (target leakage)
#   2. Features are admission-time predictors only (no discharge/outcome info)
#   3. Target separated from features before train/test split
banner("MODEL 1: 30-DAY READMISSION RISK")

X_ra = rf_df[RA_FEATS].fillna(0).values
y_ra = rf_df["readmitted_within_30d"].astype(int).values

sub(f"Features: {len(RA_FEATS)} | Samples: {len(X_ra)} | Positive: {y_ra.sum()} ({y_ra.mean()*100:.1f}%)")

ra_out = compare_classifiers(
    experiment_name="Readmission_Risk",
    X=X_ra, y=y_ra, feat_names=RA_FEATS,
    task_label="30-Day Readmission Risk",
    lr_params={"C": 0.1, "max_iter": 2000, "class_weight": "balanced",
        "random_state": 42, "solver": "lbfgs"},
    rf_params={"n_estimators": 150, "max_depth": 10, "min_samples_leaf": 5,
               "class_weight": "balanced_subsample", "random_state": 42, "n_jobs": -1},
)

# Save best model
joblib.dump(ra_out["best_pipeline"],   MODELS / "model_readmission.pkl")
joblib.dump(RA_FEATS,                  MODELS / "readmission_feature_cols.pkl")
ok(f"Saved model_readmission.pkl  ({ra_out['best_model_name']})")

# Save both models individually too
for mn, res in ra_out["results"].items():
    fname = f"model_readmission_{mn.lower()}.pkl"
    joblib.dump(res["pipeline"], MODELS / fname)

# Collect metrics
ra_best = ra_out["results"][ra_out["best_model_name"]]
ra_lr   = ra_out["results"]["LogisticRegression"]
ra_rf   = ra_out["results"]["RandomForest"]
ra_xgb  = ra_out["results"]["XGBoost"]

metrics_log["readmission"] = {
    "best_model":      ra_out["best_model_name"],
    "auc_roc":         ra_best["auc_roc"],
    "auc_pr":          ra_best["auc_pr"],
    "f1_score":        ra_best["f1"],
    "precision":       ra_best["precision"],
    "recall":          ra_best["recall"],
    "accuracy":        ra_best["accuracy"],
    "cv_auc_mean":     ra_best["cv_auc_mean"],
    "cv_auc_std":      ra_best["cv_auc_std"],
    "positive_rate_pct": round(y_ra.mean()*100, 2),
    "top_features":    ra_best["feature_importance"].head(8).index.tolist(),
    "confusion_matrix":ra_best["cm"].tolist(),
    "model_comparison": {
        "LogisticRegression": {k: ra_lr[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
        "RandomForest": {k: ra_rf[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
        "XGBoost": {k: ra_xgb[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
    },
    "sentinel": ra_out["sentinel"],
    "data_imbalance": data_imbalance_analysis(y_ra, "classification"),
}
sentinel_log["readmission"] = ra_out["sentinel"]


# ══════════════════════════════════════════════════════════════
#  MODEL 2 — PATIENT RISK SCORE
# ══════════════════════════════════════════════════════════════
# ANTI-LEAKAGE MEASURES:
#   1. Removed "high_utilizer" and "icu_ever" - derived from target (target leakage)
#   2. Removed "comorbidity_count" calculation - uses same pattern as target
#   3. Uses only historical admission/ED data and patient attributes
#   4. Target defined by utilization patterns, features don't include derived indicators
banner("MODEL 2: PATIENT RISK STRATIFICATION")

X_pr = pr_df[PR_FEATS].fillna(0).values
y_pr = pr_df["high_risk_patient"].astype(int).values

sub(f"Features: {len(PR_FEATS)} | Samples: {len(X_pr)} | High-risk: {y_pr.sum()} ({y_pr.mean()*100:.1f}%)")

pr_out = compare_classifiers(
    experiment_name="Patient_Risk_Score",
    X=X_pr, y=y_pr, feat_names=PR_FEATS,
    task_label="Patient Risk Stratification",
    lr_params={"C": 1.0, "max_iter": 1000, "class_weight": "balanced",
               "solver": "lbfgs", "random_state": 42},
    rf_params={"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 5,
               "class_weight": "balanced", "random_state": 42, "n_jobs": -1},
)

joblib.dump(pr_out["best_pipeline"],  MODELS / "model_patient_risk.pkl")
joblib.dump(PR_FEATS,                 MODELS / "patient_risk_feature_cols.pkl")

# Risk tier thresholds from best model probabilities
best_pr_probs = pr_out["results"][pr_out["best_model_name"]]["y_prob"]
thr = {"low": float(np.percentile(best_pr_probs, 33)),
       "mid": float(np.percentile(best_pr_probs, 66))}
joblib.dump(thr, MODELS / "risk_thresholds.pkl")

for mn, res in pr_out["results"].items():
    joblib.dump(res["pipeline"], MODELS / f"model_patient_risk_{mn.lower()}.pkl")
ok(f"Saved model_patient_risk.pkl  ({pr_out['best_model_name']})")

pr_best = pr_out["results"][pr_out["best_model_name"]]
pr_lr   = pr_out["results"]["LogisticRegression"]
pr_rf   = pr_out["results"]["RandomForest"]
pr_xgb  = pr_out["results"]["XGBoost"]

metrics_log["patient_risk"] = {
    "best_model":      pr_out["best_model_name"],
    "auc_roc":         pr_best["auc_roc"],
    "auc_pr":          pr_best["auc_pr"],
    "f1_score":        pr_best["f1"],
    "precision":       pr_best["precision"],
    "recall":          pr_best["recall"],
    "accuracy":        pr_best["accuracy"],
    "cv_auc_mean":     pr_best["cv_auc_mean"],
    "cv_auc_std":      pr_best["cv_auc_std"],
    "positive_rate_pct": round(y_pr.mean()*100, 2),
    "top_features":    pr_best["feature_importance"].head(8).index.tolist(),
    "risk_thresholds": {"low": round(thr["low"],3), "mid": round(thr["mid"],3)},
    "model_comparison": {
        "LogisticRegression": {k: pr_lr[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
        "RandomForest": {k: pr_rf[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
        "XGBoost": {k: pr_xgb[k] for k in
            ["auc_roc","auc_pr","f1","precision","recall","cv_auc_mean","train_time_sec"]},
    },
    "sentinel": pr_out["sentinel"],
    "data_imbalance": data_imbalance_analysis(y_pr, "classification"),
}
sentinel_log["patient_risk"] = pr_out["sentinel"]


# ══════════════════════════════════════════════════════════════
#  MODEL 3 — ED DEMAND FORECAST
# ══════════════════════════════════════════════════════════════
# ANTI-LEAKAGE MEASURES:
#   1. All lag features are properly shifted (lag7, lag14) - no future info leakage
#   2. Rolling averages use .shift(1) - can't use today's data to predict today
#   3. Temporal features (dow, month, season) are independent of visit count
#   4. Holiday/weather proxies are external variables (not future-dependent)
banner("MODEL 3: ED DAILY DEMAND FORECAST")

X_ed = ed_df[ED_FEATS].fillna(0).values
y_ed = ed_df["visit_count"].values

sub(f"Features: {len(ED_FEATS)} | Samples: {len(X_ed)} | Mean daily visits: {y_ed.mean():.2f}")

ed_out = compare_regressors(
    experiment_name="ED_Demand_Forecast",
    X=X_ed, y=y_ed, feat_names=ED_FEATS,
    task_label="ED Daily Demand Forecast",
)
arima_out = fit_arima_ed_demand(ed_df)

# Log ARIMA to MLflow
mlflow.set_experiment("ED_Demand_Forecast")
with mlflow.start_run(run_name="ED Daily Demand Forecast__ARIMA"):
    mlflow.log_param("model_type", "ARIMA")
    mlflow.log_param("task", "ED Daily Demand Forecast")
    mlflow.log_param("order", "(1,1,1)")
    mlflow.log_param("seasonal_order", "(1,0,1,7)")
    mlflow.log_metric("mae", arima_out["mae"])
    mlflow.log_metric("rmse", arima_out["rmse"])
    mlflow.log_metric("r2", arima_out["r2"])
    mlflow.log_metric("mape_pct", arima_out["mape_pct"])

joblib.dump(ed_out["best_pipeline"],  MODELS / "model_ed_demand.pkl")
joblib.dump(ED_FEATS,                 MODELS / "ed_demand_feature_cols.pkl")

for mn, res in ed_out["results"].items():
    joblib.dump(res["pipeline"], MODELS / f"model_ed_demand_{mn.lower()}.pkl")
ok(f"Saved model_ed_demand.pkl  ({ed_out['best_model_name']})")

ed_best = ed_out["results"][ed_out["best_model_name"]]
ed_rr   = ed_out["results"]["RidgeRegression"]
ed_rfr  = ed_out["results"]["RandomForestRegressor"]
ed_gbr  = ed_out["results"]["GradientBoostingRegressor"]
ed_xgb  = ed_out["results"]["XGBoostRegressor"]

metrics_log["ed_demand"] = {
    "best_model":    ed_out["best_model_name"],
    "mae":           ed_best["mae"],
    "rmse":          ed_best["rmse"],
    "r2":            ed_best["r2"],
    "mape_pct":      ed_best["mape_pct"],
    "cv_r2_mean":    ed_best["cv_r2_mean"],
    "cv_r2_std":     ed_best["cv_r2_std"],
    "mean_daily_visits": round(float(y_ed.mean()), 2),
    "top_features":  ed_best["feature_importance"].head(5).index.tolist(),
    "model_comparison": {
        "RidgeRegression": {k: ed_rr[k] for k in
            ["mae","rmse","r2","mape_pct","cv_r2_mean","train_time_sec"]},
        "RandomForestRegressor": {k: ed_rfr[k] for k in
            ["mae","rmse","r2","mape_pct","cv_r2_mean","train_time_sec"]},
        "GradientBoostingRegressor": {k: ed_gbr[k] for k in
            ["mae","rmse","r2","mape_pct","cv_r2_mean","train_time_sec"]},
        "XGBoostRegressor": {k: ed_xgb[k] for k in
            ["mae","rmse","r2","mape_pct","cv_r2_mean","train_time_sec"]},
        "ARIMA": {
            "mae": arima_out["mae"],
            "rmse": arima_out["rmse"],
            "r2": arima_out["r2"],
            "mape_pct": arima_out["mape_pct"],
            "train_time_sec": arima_out["train_time_sec"],
        },
    },
    "sentinel": ed_out["sentinel"],
    "data_imbalance": ed_out.get("data_imbalance", data_imbalance_analysis(y_ed, "regression")),
}
sentinel_log["ed_demand"] = ed_out["sentinel"]


# ══════════════════════════════════════════════════════════════
#  SENTINEL ANALYSIS — CLINICAL TEXT (READMISSION REASONS)
# ══════════════════════════════════════════════════════════════
banner("SENTINEL — Clinical Text Sentiment Analysis")

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

CLINICAL_NOTES = [
    ("Patient discharged in stable condition, all vitals normal. Follow-up scheduled.", "positive"),
    ("Readmitted due to severe chest pain and shortness of breath. Condition critical.", "negative"),
    ("Medication non-compliance led to uncontrolled diabetes and acute kidney injury.", "negative"),
    ("Recovery progressing well. Patient educated on wound care and diet.", "positive"),
    ("Unexpected deterioration post-surgery, transferred to ICU for monitoring.", "negative"),
    ("Routine follow-up. No signs of infection. Sutures removed successfully.", "positive"),
    ("Patient left against medical advice before completing antibiotic course.", "negative"),
    ("Excellent response to treatment. Discharged with outpatient physio referral.", "positive"),
    ("High readmission risk due to poor social support and multiple comorbidities.", "negative"),
    ("No complications. Patient ambulatory, eating well, pain controlled.", "positive"),
    ("Sepsis secondary to wound infection. Broad-spectrum antibiotics initiated.", "negative"),
    ("Palliative care consultation completed. Comfort measures in place.", "neutral"),
    ("COPD exacerbation managed with nebulizers. O2 sats improved to 96%.", "positive"),
    ("Fall risk elevated. Occupational therapy assessment requested.", "neutral"),
    ("Discharge delayed due to social circumstances. Awaiting placement.", "negative"),
]

analyzer  = SentimentIntensityAnalyzer()
sent_rows = []

for note, true_label in CLINICAL_NOTES:
    scores  = analyzer.polarity_scores(note)
    compound = scores["compound"]
    predicted = "positive" if compound >= 0.05 else ("negative" if compound <= -0.05 else "neutral")
    sent_rows.append({
        "note":           note[:70] + "...",
        "true_label":     true_label,
        "predicted":      predicted,
        "compound_score": round(compound, 4),
        "positive":       round(scores["pos"], 3),
        "negative":       round(scores["neg"], 3),
        "neutral":        round(scores["neu"], 3),
        "correct":        true_label == predicted,
    })

sent_df = pd.DataFrame(sent_rows)
sent_acc = sent_df["correct"].mean()

print(f"\n  Clinical Sentiment Analysis — {len(CLINICAL_NOTES)} notes")
print(f"  {'Note':<72} {'True':8} {'Pred':8} {'Compound':10} {'✓'}")
print(f"  {'─'*72} {'─'*8} {'─'*8} {'─'*10} {'─'*5}")
for _, r in sent_df.iterrows():
    tick = "✅" if r["correct"] else "❌"
    print(f"  {r['note']:<72} {r['true_label']:8} {r['predicted']:8} {r['compound_score']:>10.4f} {tick}")
print(f"\n  Sentiment Accuracy: {sent_acc*100:.1f}%")

sent_df.to_csv(MODELS / "sentinel_sentiment.csv", index=False)
ok("Saved sentinel_sentiment.csv")

# Log to MLflow
mlflow.set_experiment("Sentinel_Monitoring")
with mlflow.start_run(run_name="Clinical_Sentiment_Analysis"):
    mlflow.log_metric("sentiment_accuracy", round(sent_acc, 4))
    mlflow.log_metric("n_notes_analyzed",   len(CLINICAL_NOTES))
    mlflow.log_artifact(str(MODELS / "sentinel_sentiment.csv"))

metrics_log["sentinel_sentiment"] = {
    "notes_analyzed":   len(CLINICAL_NOTES),
    "accuracy_pct":     round(sent_acc*100, 2),
    "mean_compound":    round(sent_df["compound_score"].mean(), 4),
    "positive_rate":    round((sent_df["predicted"]=="positive").mean()*100, 2),
    "negative_rate":    round((sent_df["predicted"]=="negative").mean()*100, 2),
    "neutral_rate":     round((sent_df["predicted"]=="neutral").mean()*100, 2),
    "checked_at":       datetime.now().isoformat(),
}


# ══════════════════════════════════════════════════════════════
#  WRITE model_metrics.json  (comprehensive)
# ══════════════════════════════════════════════════════════════
banner("WRITING model_metrics.json")

# Ensure all numpy types are serializable
def np_safe(obj):
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.ndarray,)):  return obj.tolist()
    if isinstance(obj, dict):           return {k: np_safe(v) for k,v in obj.items()}
    if isinstance(obj, list):           return [np_safe(v) for v in obj]
    return obj

metrics_out = np_safe(metrics_log)
with open(MODELS / "model_metrics.json", "w") as f:
    json.dump(metrics_out, f, indent=2)

ok(f"model_metrics.json written  ({len(json.dumps(metrics_out))} bytes)")
print(f"\n  Contents:")
for section, data in metrics_out.items():
    if isinstance(data, dict):
        print(f"    {section}:")
        for k,v in data.items():
            if k not in ("sentinel","model_comparison","confusion_matrix","top_features"):
                print(f"      {k}: {v}")


# ══════════════════════════════════════════════════════════════
#  FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
banner("✅  ALL MODELS TRAINED — SUMMARY")
ra_m = metrics_out["readmission"]
pr_m = metrics_out["patient_risk"]
ed_m = metrics_out["ed_demand"]
ss_m = metrics_out["sentinel_sentiment"]

print(f"""
  ┌─────────────────────────────────────────────────────┐
  │  Task                   Best Model         Score    │
  ├─────────────────────────────────────────────────────┤
  │  30-d Readmission Risk  {ra_m['best_model']:18s}  AUC {ra_m['auc_roc']:.4f} │
  │  Patient Risk Score     {pr_m['best_model']:18s}  AUC {pr_m['auc_roc']:.4f} │
  │  ED Demand Forecast     {ed_m['best_model']:18s}  R²  {ed_m['r2']:.4f} │
  ├─────────────────────────────────────────────────────┤
  │  Sentinel - Readmission {ra_m['sentinel']['sentinel_status']:18s}             │
  │  Sentinel - PatientRisk {pr_m['sentinel']['sentinel_status']:18s}             │
  │  Sentinel - ED Demand   {ed_m['sentinel']['sentinel_status']:18s}             │
  │  Sentiment Analysis     {ss_m['accuracy_pct']:>5.1f}% accuracy                │
  └─────────────────────────────────────────────────────┘

  MLflow runs stored in: {MLFLOW_URI}
  Run `mlflow ui --backend-store-uri {MLFLOW_URI}` to view
""")
