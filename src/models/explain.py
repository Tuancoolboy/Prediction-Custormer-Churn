"""SHAP global and local explanations for the registered champion."""
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
import shap
from src.features.transforms import transform


def explain(sample_size=30):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    state = json.loads(Path("artifacts/selected.json").read_text())
    name = state["model_name"]
    version = MlflowClient().get_model_version_by_alias(name, "champion")
    pipeline = mlflow.sklearn.load_model(f"models:/{name}@champion")
    data = pd.read_parquet("data/processed/telco")
    splits = pd.read_csv("data/processed/splits.csv")
    data = data.merge(splits, on="customerID", validate="one_to_one")
    sample = transform(data.loc[data.split.eq("test")].head(sample_size))
    transformed = pipeline.named_steps["preprocessor"].transform(sample)
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    estimator = pipeline.named_steps["model"]
    explainer = shap.Explainer(estimator.predict_proba, transformed[:20], algorithm="permutation")
    values = explainer(transformed, max_evals=2 * transformed.shape[1] + 1)
    if values.values.ndim == 3:
        values = values[:, :, 1]
    values.feature_names = list(names)
    Path("reports/shap").mkdir(parents=True, exist_ok=True)
    shap.plots.beeswarm(values, show=False, max_display=20)
    plt.tight_layout(); plt.savefig("reports/shap/beeswarm.png", dpi=150); plt.close()
    shap.plots.waterfall(values[0], show=False, max_display=20)
    plt.tight_layout(); plt.savefig("reports/shap/waterfall.png", dpi=150); plt.close()
    print(f"SHAP for model version {version.version}: reports/shap")


if __name__ == "__main__":
    explain()
