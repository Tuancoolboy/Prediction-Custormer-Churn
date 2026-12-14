# Customer Churn Prediction — End-to-End MLOps

Portfolio project using the IBM Telco churn dataset: data validation with Spark, reproducible stratified split, nine-model benchmark, MLflow tracking and Registry promotion, FastAPI inference, a public web UI, Prometheus/Grafana monitoring, drift reports, and GitHub Actions CI. The deployed model is an export of MLflow `telco-churn@champion` version 1. See [DEPLOYMENT.md](DEPLOYMENT.md) for the GitHub → Render/Vercel delivery path.

- [Live demo on Vercel](https://prediction-customer-churn-mlops.vercel.app/)
- [FastAPI on Render](https://prediction-custormer-churn.onrender.com/docs)
- [Passing GitHub Actions run](https://github.com/Tuancoolboy/Prediction-Custormer-Churn/actions/runs/49228328656)

```mermaid
flowchart LR
    A[IBM Telco CSV] --> B[Spark validation]
    B --> C[Train / validation / test]
    C --> D[Benchmark + MLflow]
    D --> E[Champion export]
    E --> F[GitHub Actions]
    F --> G[Render FastAPI]
    F --> H[Vercel UI]
    H --> G
    G --> I[Metrics + prediction logs]
```

The held-out test has **PR-AUC 0.6629**, **ROC-AUC 0.8379**, and **F1 0.6230**. See [RUN_RESULTS.md](RUN_RESULTS.md) and the machine-readable [`evidence/evaluation.json`](evidence/evaluation.json) for the full results and verification limits.

**Đã chạy thành công flow Docker local ngày 11/12/2026.** Xem [kết quả benchmark và xác minh service](RUN_RESULTS.md). Lệnh chạy đầy đủ: `sh scripts/run_stack.sh`.

This implementation follows [document.md](document.md) and uses the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It runs on CPU. The original repository instructions are in [README_legacy.md](README_legacy.md).

## Setup

Python 3.11 and Java 17 or 21 are recommended. From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_dataset.py
```

The downloader writes `data/raw/telco.csv`. Kaggle may require authentication; if so, download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from the linked Kaggle page and place it at `data/raw/telco.csv`. Raw data, generated Parquet, model artifacts, logs, reports, and the MLflow database are ignored by Git.

## Run the offline pipeline

```bash
python -m src.data.spark_processing
python -m src.data.split
python -m src.models.train --config configs/train.yaml
python -m src.models.evaluate --config configs/train.yaml
python -m src.models.register --config configs/train.yaml
python -m scripts.export_champion --db mlflow.db
```

Spark validates the 7,043-row snapshot and writes data quality stats and Parquet. The split is stratified 70/15/15 with seed 42 and persisted by ID. Training compares Dummy, Logistic Regression, Decision Tree, Random Forest, XGBoost, Gaussian Naive Bayes, KNN, AdaBoost and Gradient Boosting under the same three-fold train CV protocol. The selection and F1 threshold use validation only. The held-out test is evaluated once. MLflow uses local SQLite and stores the complete sklearn preprocessing/model pipeline. `champion` points to the selected registered version.

Start the MLflow UI if desired:

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

## Run the online demo

```bash
uvicorn src.serving.main:app --host 127.0.0.1 --port 8000
```

Open the FastAPI web UI at <http://127.0.0.1:8000/>. API docs are at <http://127.0.0.1:8000/docs>. The API exposes `/health`, `/ready`, `/predict`, `/predict/batch`, and `/metrics`. It returns 503 until a registered model loads, 422 for invalid input, and logs accepted predictions to `logs/predictions.jsonl` without customer IDs. The earlier Streamlit app remains at `app/streamlit_app.py` as an optional legacy demo.

For a quick UI preview with the existing local artifact, run `MODEL_SOURCE=local python -m uvicorn src.serving.main:app --host 127.0.0.1 --port 8000` instead. This uses `artifacts/local_champion.joblib` and does not require Docker or MLflow.

## Monitoring and tests

```bash
python -m src.models.explain
python -m src.monitoring.drift --logs logs/predictions.jsonl
python -m src.monitoring.drift --logs logs/predictions.jsonl --simulate-shift
pytest -q
```

The drift report compares training features with logged prediction inputs; the second command deliberately shifts `MonthlyCharges` and labels the output simulated. Performance metrics require actual future churn outcomes. A drift signal alone does not demonstrate lower model quality.

Docker Compose can run the full batch and demo after Docker Desktop is started:

```bash
docker compose --profile batch run --rm batch
docker compose up -d mlflow api prometheus grafana
```

Prometheus: <http://127.0.0.1:9090>. Grafana: <http://127.0.0.1:3000> (local default admin credentials). The provisioned dashboard shows request rate, 5xx rate, and p95 latency. Compose mounts the project into all Python services so the SQLite registry and model artifacts remain accessible. On Apple Silicon, set the Java path in the container only if your image differs from Debian's default.

## Notes

The snapshot does not contain transaction history or future outcomes. The `avg_charge_per_month` feature is computed identically offline and online; imputation, encoding and scaling are fitted inside each training fold. `customerID` and `target` are excluded from model inputs. The old Kafka/Feast/Kubernetes experiments remain in the repository as reference material but are not required for this local workflow.

## Sandbox restricted execution

If Codex's terminal reports `Could not resolve host: pypi.org` while your browser can open PyPI, or `Operation not permitted` when connecting to Docker Desktop, those are execution sandbox restrictions. Run `sh scripts/run_full_local.sh` in your normal Terminal to install and execute the full local pipeline. It uses the real Kaggle CSV already at `data/raw/telco.csv`, registers the selected model, replays held-out rows through the API, creates Evidently reports and SHAP plots, and runs tests. Afterward, `docker compose up -d mlflow api prometheus grafana` starts the service demo.

The independent `python -m src.models.local_benchmark` path uses installed sklearn/XGBoost packages and the same fixed splits to produce real-data metrics in `reports/local_benchmark.json` when Spark or MLflow is unavailable. Its artifact is marked `local-unregistered`; it does not substitute for MLflow Registry. To serve that artifact locally, set `MODEL_SOURCE=local` before starting the API. `python -m scripts.replay_test` and `python -m src.monitoring.local_drift` generate a clearly labeled offline statistical drift check from real held-out rows. The full pipeline uses Spark, MLflow and Evidently as specified in `document.md`.

## Full Docker flow and evidence

Run `sh scripts/run_stack.sh` in a terminal with access to Docker Desktop. This builds the Python environment inside Docker, runs Spark/training/registry, starts MLflow/FastAPI web UI/Prometheus/Grafana, and verifies real HTTP predictions against the model loaded directly from the registry. It then creates Evidently reports and SHAP explanations and runs tests. Docker stores its registry at `artifacts/docker/mlflow.db` to avoid mixing host artifact paths with container paths.

`reports/stack_verification.json` records whether HTTP verification passed, the registered model version, prediction parity, input rejection, and Prometheus scrape status. The script stops on any error. A passing HTTP report alone does not imply later SHAP/drift/tests succeeded; the script must exit successfully. This flow still requires an actual Docker run; syntax checks do not prove service health.

# Prediction-Custormer-Churn
