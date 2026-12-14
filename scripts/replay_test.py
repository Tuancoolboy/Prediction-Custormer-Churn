"""Replay held-out Kaggle rows through the real locally trained API."""
import os
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient
from src.features.transforms import transform
from src.serving.main import app


def replay(limit=300):
    os.environ.setdefault("MODEL_SOURCE", "local")
    os.environ.setdefault("PREDICTION_LOG", "logs/replay_test.jsonl")
    log_path = Path(os.environ["PREDICTION_LOG"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")
    raw = pd.read_csv("data/raw/telco.csv", dtype={"TotalCharges": "string"}, keep_default_na=False)
    splits = pd.read_csv("data/processed/splits.csv")
    data = raw.merge(splits, on="customerID", validate="one_to_one")
    train = data.loc[data.split.eq("train")]
    if os.environ["MODEL_SOURCE"] == "local":
        transform(train).to_parquet("data/processed/reference_local.parquet", index=False)
    test = data.loc[data.split.eq("test")].head(limit)
    records = test.drop(columns=["customerID", "Churn", "split"]).to_dict("records")
    for record in records:
        value = record["TotalCharges"]
        record["TotalCharges"] = None if str(value).strip() == "" else float(value)
    with TestClient(app) as client:
        ready = client.get("/ready")
        ready.raise_for_status()
        for start in range(0, len(records), 100):
            response = client.post("/predict/batch", json=records[start:start + 100])
            response.raise_for_status()
        metrics = client.get("/metrics")
        metrics.raise_for_status()
        print(f"Replayed {len(records)} held-out Kaggle customers through API; model={ready.json()['model_version']}")
        print(metrics.text.splitlines()[0])


if __name__ == "__main__":
    replay()
