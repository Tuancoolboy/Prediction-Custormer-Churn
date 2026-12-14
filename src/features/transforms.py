"""Shared, parameter-free feature transformation for batch and serving."""
import pandas as pd

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "avg_charge_per_month", "SeniorCitizen"]
CATEGORICAL = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
RAW_FEATURES = [x for x in NUMERIC if x != "avg_charge_per_month"] + CATEGORICAL
FEATURES = NUMERIC + CATEGORICAL


def transform(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(RAW_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    result = frame[RAW_FEATURES].copy()
    for col in NUMERIC:
        if col != "avg_charge_per_month":
            result[col] = pd.to_numeric(result[col].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
    result["avg_charge_per_month"] = result["TotalCharges"].div(result["tenure"].where(result["tenure"] > 0))
    return result[FEATURES]
