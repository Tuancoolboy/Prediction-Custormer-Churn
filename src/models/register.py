"""Register the selected model and assign its champion alias."""
import argparse
import json
import os
from pathlib import Path
import mlflow
from mlflow.tracking import MlflowClient
import yaml


def register(config_path="configs/train.yaml"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    state = json.loads(Path("artifacts/selected.json").read_text())
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["tracking_uri"]))
    version = mlflow.register_model(state["model_uri"], cfg["model_name"])
    client = MlflowClient()
    client.set_model_version_tag(cfg["model_name"], version.version, "threshold", str(state["threshold"]))
    client.set_registered_model_alias(cfg["model_name"], "champion", version.version)
    print(f"{cfg['model_name']} version {version.version} -> champion")
    return version.version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train.yaml")
    register(parser.parse_args().config)
