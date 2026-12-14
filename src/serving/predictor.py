import json
import os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from src.features.transforms import transform


class Predictor:
    def __init__(self):
        self.model = None
        self.version = None
        self.threshold = None

    def load(self):
        if os.getenv("MODEL_SOURCE") == "local":
            import joblib
            bundle = joblib.load(os.getenv("LOCAL_MODEL_PATH", "artifacts/local_champion.joblib"))
            self.model = bundle["pipeline"]
            self.threshold = float(bundle["threshold"])
            self.version = str(bundle.get("version", "local-unregistered"))
            return
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        name = os.getenv("MODEL_NAME", "telco-churn")
        alias = os.getenv("MODEL_ALIAS", "champion")
        version = MlflowClient().get_model_version_by_alias(name, alias)
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        self.model, self.version = model, str(version.version)
        self.threshold = float(version.tags["threshold"])

    def predict(self, records):
        if self.model is None:
            raise RuntimeError("Model unavailable")
        frame = transform(pd.DataFrame(records))
        probabilities = self.model.predict_proba(frame)[:, 1]
        return [{"churn_probability": float(p), "prediction": int(p >= self.threshold),
                 "threshold": self.threshold, "model_version": self.version} for p in probabilities]

    def log(self, records, predictions, latency_ms):
        path = Path(os.getenv("PREDICTION_LOG", "logs/predictions.jsonl"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for record, result in zip(records, predictions):
                f.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "features": record,
                                    "prediction": result, "latency_ms": latency_ms}) + "\n")
