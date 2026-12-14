"""Real-data benchmark when Spark/MLflow installation is unavailable.

Uses the same fixed IDs, features, CV grids and metrics as train.py. It does not
register a model or claim to have run Spark.
"""
import hashlib
import json
import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from src.features.transforms import transform
from src.models.train import best_threshold, candidates, metrics


def run():
    raw_path = Path("data/raw/telco.csv")
    raw = pd.read_csv(raw_path, dtype={"TotalCharges": "string"}, keep_default_na=False)
    if raw.customerID.duplicated().any() or set(raw.Churn.unique()) != {"Yes", "No"}:
        raise ValueError("Invalid raw IDs or target labels")
    raw["target"] = raw.Churn.eq("Yes").astype(int)
    splits = pd.read_csv("data/processed/splits.csv")
    data = raw.merge(splits, on="customerID", validate="one_to_one")
    if len(data) != len(raw):
        raise ValueError("Split IDs do not cover all raw rows")
    x, y = transform(data), data.target
    masks = {name: data.split.eq(name).to_numpy() for name in ["train", "validation", "test"]}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    leaderboard = []
    best = None
    for name, (pipeline, grid) in candidates(42).items():
        started = time.monotonic()
        search = GridSearchCV(pipeline, grid, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
        search.fit(x.loc[masks["train"]], y.loc[masks["train"]])
        p = search.predict_proba(x.loc[masks["validation"]])[:, 1]
        threshold = best_threshold(y.loc[masks["validation"]], p)
        result = {"model": name, "cv_pr_auc": float(search.best_score_), "validation": metrics(y.loc[masks["validation"]], p, threshold),
                  "threshold": threshold, "params": search.best_params_, "train_seconds": time.monotonic() - started}
        leaderboard.append(result)
        print(json.dumps(result), flush=True)
        if name != "dummy" and (best is None or (result["validation"]["pr_auc"], result["validation"]["f1"]) >
                                          (best["result"]["validation"]["pr_auc"], best["result"]["validation"]["f1"])):
            best = {"result": result, "pipeline": search.best_estimator_}
    if best["result"]["validation"]["pr_auc"] <= leaderboard[0]["validation"]["pr_auc"]:
        raise RuntimeError("No model beats dummy baseline")
    test_p = best["pipeline"].predict_proba(x.loc[masks["test"]])[:, 1]
    report = {"source": "real Kaggle CSV, pandas fallback because PySpark/MLflow unavailable", "dataset_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
              "split_counts": {k: int(v.sum()) for k, v in masks.items()}, "leaderboard": leaderboard,
              "selected_model": best["result"]["model"], "threshold": best["result"]["threshold"],
              "test": metrics(y.loc[masks["test"]], test_p, best["result"]["threshold"])}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/local_benchmark.json").write_text(json.dumps(report, indent=2))
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump({"pipeline": best["pipeline"], "threshold": best["result"]["threshold"], "model": best["result"]["model"]}, "artifacts/local_champion.joblib")
    print(json.dumps({"selected_model": report["selected_model"], "test": report["test"]}), flush=True)
    return report


if __name__ == "__main__":
    run()
