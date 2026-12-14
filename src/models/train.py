"""Benchmark, select on validation, test once, and log a complete model to MLflow."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from src.features.transforms import CATEGORICAL, FEATURES, NUMERIC, transform


def metrics(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def best_threshold(y, p):
    y, p = np.asarray(y), np.asarray(p)
    candidates = np.unique(np.r_[0.05, np.arange(.05, .951, .01), .95])
    return float(max(candidates, key=lambda t: (f1_score(y, p >= t, zero_division=0), -abs(t - .5))))


def pipeline(model, scaled=False):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scaled:
        numeric_steps.append(("scale", StandardScaler()))
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                    ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ], sparse_threshold=0.0)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def candidates(seed):
    return {
        "dummy": (pipeline(DummyClassifier(strategy="prior")), {}),
        "logistic_regression": (pipeline(LogisticRegression(max_iter=1000, random_state=seed), True), {"model__C": [.1, 1.0, 10.0]}),
        "decision_tree": (pipeline(DecisionTreeClassifier(random_state=seed)), {"model__max_depth": [3, 6, 10]}),
        "random_forest": (pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)), {"model__n_estimators": [100, 200], "model__max_depth": [5, 10]}),
        "gaussian_nb": (pipeline(GaussianNB()), {}),
        "knn": (pipeline(KNeighborsClassifier(), True), {"model__n_neighbors": [5, 11]}),
        "adaboost": (pipeline(AdaBoostClassifier(random_state=seed)), {"model__n_estimators": [50, 100]}),
        "gradient_boosting": (pipeline(GradientBoostingClassifier(random_state=seed)), {"model__max_depth": [2, 3]}),
        "xgboost": (pipeline(XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss", tree_method="hist")),
                    {"model__learning_rate": [.05, .1], "model__max_depth": [3, 5], "model__n_estimators": [100, 200], "model__scale_pos_weight": [1, 2]}),
    }


def run(config_path="configs/train.yaml"):
    import mlflow
    import mlflow.sklearn
    config = yaml.safe_load(Path(config_path).read_text())
    data = pd.read_parquet(config["processed_path"])
    splits = pd.read_csv(config["split_path"])
    if splits.customerID.duplicated().any() or set(data.customerID) != set(splits.customerID):
        raise ValueError("Split IDs must uniquely cover the dataset")
    data = data.merge(splits, on="customerID", validate="one_to_one")
    x = transform(data)
    y = data.target.astype(int)
    masks = {s: data.split.eq(s).to_numpy() for s in ["train", "validation", "test"]}
    if any(not mask.any() for mask in masks.values()):
        raise ValueError("All splits must have rows")
    raw_hash = hashlib.sha256(Path(config["raw_path"]).read_bytes()).hexdigest()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", config["tracking_uri"]))
    mlflow.set_experiment("telco-churn")
    seed = int(config["seed"])
    cv = StratifiedKFold(n_splits=int(config["cv_folds"]), shuffle=True, random_state=seed)
    leaderboard = []
    best = None
    for name, (estimator, grid) in candidates(seed).items():
        start = time.monotonic()
        with mlflow.start_run(run_name=name) as run_info:
            search = GridSearchCV(estimator, grid, scoring="average_precision", cv=cv, n_jobs=1, refit=True)
            search.fit(x.loc[masks["train"]], y.loc[masks["train"]])
            val_p = search.predict_proba(x.loc[masks["validation"]])[:, 1]
            threshold = best_threshold(y.loc[masks["validation"]], val_p)
            val_metrics = metrics(y.loc[masks["validation"]], val_p, threshold)
            duration = time.monotonic() - start
            mlflow.log_params({"model_name": name, "seed": seed, "dataset_sha256": raw_hash, **search.best_params_})
            mlflow.log_metrics({"cv_pr_auc": search.best_score_, "train_seconds": duration,
                                **{f"validation_{k}": v for k, v in val_metrics.items()}})
            mlflow.set_tags({"feature_schema": json.dumps(FEATURES), "split_seed": str(seed)})
            row = {"model": name, "run_id": run_info.info.run_id, "cv_pr_auc": float(search.best_score_),
                   "threshold": threshold, "validation": val_metrics, "params": search.best_params_}
            leaderboard.append(row)
            if name != "dummy" and (best is None or (val_metrics["pr_auc"], val_metrics["f1"]) >
                                          (best["validation"]["pr_auc"], best["validation"]["f1"])):
                best = {**row, "estimator": search.best_estimator_}
    if best is None:
        raise RuntimeError("No eligible model")
    dummy_pr_auc = next(row["validation"]["pr_auc"] for row in leaderboard if row["model"] == "dummy")
    if best["validation"]["pr_auc"] <= dummy_pr_auc:
        raise RuntimeError("Best validation PR-AUC does not beat dummy baseline; refusing to register")
    test_p = best["estimator"].predict_proba(x.loc[masks["test"]])[:, 1]
    test_metrics = metrics(y.loc[masks["test"]], test_p, best["threshold"])
    report = {"dataset_sha256": raw_hash, "split_counts": {k: int(v.sum()) for k, v in masks.items()},
              "leaderboard": leaderboard, "selected_model": best["model"], "threshold": best["threshold"], "test": test_metrics}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation.json").write_text(json.dumps(report, indent=2))
    x.loc[masks["train"], FEATURES].to_parquet("data/processed/reference.parquet", index=False)
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact("reports/evaluation.json")
        model_info = mlflow.sklearn.log_model(best["estimator"], name="model", input_example=x.loc[masks["train"]].head(2))
    state = {"model_uri": model_info.model_uri, "run_id": best["run_id"], "model_name": config["model_name"], "threshold": best["threshold"]}
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/selected.json").write_text(json.dumps(state, indent=2))
    print(json.dumps({"selected_model": best["model"], "test": test_metrics, "model_uri": model_info.model_uri}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    run(parser.parse_args().config)
