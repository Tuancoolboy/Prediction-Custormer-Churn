"""Export the local MLflow champion as a small, reproducible serving bundle."""
import argparse
import json
import sqlite3
from pathlib import Path

import cloudpickle
import joblib


def export(db_path: Path, mlruns_path: Path, output_path: Path, model_name: str) -> dict:
    with sqlite3.connect(db_path) as db:
        row = db.execute(
            """SELECT v.version, v.source, v.run_id, t.value
               FROM registered_model_aliases AS a
               JOIN model_versions AS v ON v.name = a.name AND v.version = a.version
               JOIN model_version_tags AS t ON t.name = v.name AND t.version = v.version
               WHERE a.name = ? AND a.alias = 'champion' AND t.key = 'threshold'""",
            (model_name,),
        ).fetchone()
        if row is None:
            raise ValueError(f"No champion with a threshold tag for {model_name}")
        version, source, run_id, threshold = row
        if not source.startswith("models:/m-") or "/" in source.removeprefix("models:/"):
            raise ValueError(f"Unexpected MLflow model source: {source}")
        model_id = source.removeprefix("models:/")
        experiment_id = db.execute("SELECT experiment_id FROM runs WHERE run_uuid = ?", (run_id,)).fetchone()
        if experiment_id is None:
            raise ValueError(f"Missing MLflow run {run_id}")
    model_dir = mlruns_path / str(experiment_id[0]) / "models" / model_id / "artifacts"
    if not (model_dir / "MLmodel").is_file():
        raise FileNotFoundError(model_dir / "MLmodel")
    with (model_dir / "model.pkl").open("rb") as handle:
        pipeline = cloudpickle.load(handle)
    bundle = {"pipeline": pipeline, "threshold": float(threshold), "model": model_name,
              "version": str(version), "run_id": run_id, "model_id": model_id}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)
    return {key: value for key, value in bundle.items() if key != "pipeline"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("artifacts/docker/mlflow.db"))
    parser.add_argument("--mlruns", type=Path, default=Path("mlruns"))
    parser.add_argument("--output", type=Path, default=Path("deployment/champion.joblib"))
    parser.add_argument("--model-name", default="telco-churn")
    args = parser.parse_args()
    print(json.dumps(export(args.db, args.mlruns, args.output, args.model_name), indent=2))
