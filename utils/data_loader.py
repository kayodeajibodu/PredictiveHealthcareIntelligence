"""
utils/data_loader.py
====================
Central data loading utility for the Predictive Healthcare Intelligence Programme.
Loads all 8 CSV datasets and applies consistent type casting and index handling.
"""

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATE_COLS = {
    "admissions":    ["admission_date", "discharge_date"],
    "ed_visits":     ["arrival_datetime", "departure_datetime"],
    "lab_results":   ["drawn_at"],
    "medications":   ["start_datetime", "end_datetime"],
    "patients":      ["date_of_birth", "registered_date"],
    "readmissions":  ["original_discharge_date", "readmission_date"],
    "vitals":        ["measured_at"],
    "diagnoses":     [],
}

FILE_MAP = {
    "admissions":   "admissions.csv",
    "diagnoses":    "diagnoses.csv",
    "ed_visits":    "ed_visits.csv",
    "lab_results":  "lab_results.csv",
    "medications":  "medications.csv",
    "patients":     "patients.csv",
    "readmissions": "readmissions.csv",
    "vitals":       "vitals.csv",
}


def load(name: str) -> pd.DataFrame:
    """Load a single dataset by its logical name."""
    path = DATA_DIR / FILE_MAP[name]
    df = pd.read_csv(path, low_memory=False)
    for col in DATE_COLS.get(name, []):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col],  errors="coerce")
    return df


def load_all() -> dict:
    """Load all datasets and return as a named dict."""
    return {name: load(name) for name in FILE_MAP}


def dataset_summary(datasets: dict) -> pd.DataFrame:
    """Print a quick shape / column summary for all datasets."""
    rows = []
    for name, df in datasets.items():
        rows.append({
            "dataset":  name,
            "rows":     df.shape[0],
            "columns":  df.shape[1],
            "col_names": ", ".join(df.columns.tolist()[:5]) + " ...",
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    datasets = load_all()
    print(dataset_summary(datasets).to_string(index=False))
