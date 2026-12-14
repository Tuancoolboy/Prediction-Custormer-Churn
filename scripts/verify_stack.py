"""Verify running services and real registry inference over HTTP; fail on any mismatch."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from src.serving.predictor import Predictor


def wait_for(url, timeout=90):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            last = error
            time.sleep(2)
    raise RuntimeError(f"Service unavailable: {url}: {last}")


def verify():
    evidence = {"status": "running", "checks": {}, "mode": "real HTTP, registered model, Kaggle held-out replay"}
    report = Path("reports/stack_verification.json")
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(evidence, indent=2))
    try:
        endpoints = {"api": "http://api:8000/ready", "web_ui": "http://api:8000/",
                     "mlflow": "http://mlflow:5000/health", "grafana": "http://grafana:3000/api/health",
                     "prometheus": "http://prometheus:9090/-/ready"}
        for name, url in endpoints.items():
            response = wait_for(url)
            if name == "web_ui" and 'id="customer-form"' not in response.text:
                raise AssertionError("FastAPI UI form missing")
            evidence["checks"][name] = "healthy"
        raw = pd.read_csv("data/raw/telco.csv", dtype={"TotalCharges": "string"}, keep_default_na=False)
        splits = pd.read_csv("data/processed/splits.csv")
        data = raw.merge(splits, on="customerID", validate="one_to_one")
        frame = data.loc[data.split.eq("test")].head(300).drop(columns=["customerID", "Churn", "split"])
        records = frame.to_dict("records")
        for row in records:
            row["TotalCharges"] = float(row["TotalCharges"]) if str(row["TotalCharges"]).strip() else None
        direct = Predictor()
        direct.load()
        expected = direct.predict(records)
        actual = []
        for offset in range(0, len(records), 100):
            response = requests.post("http://api:8000/predict/batch", json=records[offset:offset + 100], timeout=30)
            response.raise_for_status()
            actual.extend(response.json())
        if len(actual) != len(records):
            raise AssertionError("Wrong response count")
        np.testing.assert_allclose([x["churn_probability"] for x in actual], [x["churn_probability"] for x in expected], rtol=0, atol=1e-10)
        if any(x["model_version"] != direct.version for x in actual):
            raise AssertionError("API registry version mismatch")
        for body, path in [({**records[0], "tenure": -1}, "/predict"), ([], "/predict/batch"), (records[:101], "/predict/batch")]:
            response = requests.post("http://api:8000" + path, json=body, timeout=10)
            if response.status_code != 422:
                raise AssertionError(f"Expected 422: {path}, got {response.status_code}")
        single = requests.post("http://api:8000/predict", json=records[0], timeout=10)
        single.raise_for_status()
        np.testing.assert_allclose(single.json()["churn_probability"], expected[0]["churn_probability"], rtol=0, atol=1e-10)
        metrics = requests.get("http://api:8000/metrics", timeout=10)
        metrics.raise_for_status()
        if "churn_http_request_duration_seconds_bucket" not in metrics.text:
            raise AssertionError("Latency histogram unavailable")
        deadline = time.monotonic() + 45
        while True:
            response = requests.get("http://prometheus:9090/api/v1/query", params={"query": 'up{job="churn_api"}'}, timeout=10)
            response.raise_for_status()
            results = response.json()["data"]["result"]
            if results and all(float(row["value"][1]) == 1 for row in results):
                break
            if time.monotonic() >= deadline:
                raise AssertionError("Prometheus has not successfully scraped the API")
            time.sleep(2)
        evidence.update(status="passed", replay_rows=len(records), model_version=direct.version,
                        api_registry_parity=True, invalid_requests_rejected=True, prometheus_scrape=True)
    except Exception as error:
        evidence.update(status="failed", error=str(error))
        raise
    finally:
        report.write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    verify()
