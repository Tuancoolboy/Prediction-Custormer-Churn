"""Integration check against a model trained from the actual Kaggle CSV."""
from pathlib import Path
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.serving.main import app, predictor


@pytest.mark.skipif(not Path("artifacts/local_champion.joblib").exists(), reason="Train local benchmark first")
def test_real_model_api(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    predictor.model = None
    raw = pd.read_csv("data/raw/telco.csv", dtype={"TotalCharges": "string"}, keep_default_na=False).iloc[0]
    row = raw.drop(labels=["customerID", "Churn"]).to_dict()
    row["TotalCharges"] = float(row["TotalCharges"])
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        response = client.post("/predict", json=row)
        assert response.status_code == 200, response.text
        body = response.json()
        assert 0 <= body["churn_probability"] <= 1
        assert body["prediction"] == int(body["churn_probability"] >= body["threshold"])
        batch = client.post("/predict/batch", json=[row, row])
        assert batch.status_code == 200
        assert len(batch.json()) == 2
        assert client.post("/predict", json={**row, "tenure": -1}).status_code == 422
        assert client.post("/predict/batch", json=[]).status_code == 422
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "churn_http_requests_total" in metrics.text
        assert "churn_http_request_duration_seconds_bucket" in metrics.text
        assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 3
