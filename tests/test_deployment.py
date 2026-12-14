"""Smoke test the exact bundled artifact and API used on Render."""
from pathlib import Path

from fastapi.testclient import TestClient

from src.serving.main import app


def test_deployed_ui_and_inference(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("LOCAL_MODEL_PATH", "deployment/champion.joblib")
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    assert Path("deployment/champion.joblib").is_file()

    customer = {
        "tenure": 12, "MonthlyCharges": 70, "TotalCharges": 840,
        "SeniorCitizen": 0, "gender": "Male", "Partner": "No",
        "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    }
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/ready").json()["model_version"] == "1"
        page = client.get("/")
        assert page.status_code == 200
        assert 'id="customer-form"' in page.text
        assert client.get("/assets/style.css").status_code == 200
        assert client.get("/assets/app.js").status_code == 200
        response = client.post("/predict", json=customer)
        assert response.status_code == 200, response.text
        result = response.json()
        assert 0 <= result["churn_probability"] <= 1
        assert result["prediction"] == int(result["churn_probability"] >= result["threshold"])
        assert client.post("/predict", json={**customer, "tenure": -1}).status_code == 422
    assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 1
