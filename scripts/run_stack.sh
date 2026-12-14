#!/bin/sh
# Full Docker execution, with real HTTP and registry verification.
set -eu
cd "$(dirname "$0")/.."
docker info >/dev/null
test -s data/raw/telco.csv
docker compose build batch mlflow api
docker compose --profile batch run --rm batch
docker compose --profile batch run --rm batch python -m scripts.export_champion
docker compose --profile batch run --rm batch sh -c 'MODEL_SOURCE=local LOCAL_MODEL_PATH=deployment/champion.joblib python -m pytest tests/test_deployment.py -q'
docker compose up -d mlflow api prometheus grafana
# Recreate API so it loads the newly promoted version at startup.
docker compose restart api
docker compose exec -T api python -m scripts.verify_stack
docker compose exec -T api python -m src.monitoring.drift
docker compose exec -T api python -m src.monitoring.drift --simulate-shift
docker compose exec -T api python -m src.models.explain
docker compose exec -T api python -m pytest tests/test_core.py tests/test_model_pipeline.py tests/test_ui.py -q
printf '\nStack checks passed. UI: http://localhost:8000 | API: http://localhost:8000/docs | MLflow: http://localhost:5000 | Grafana: http://localhost:3000\n'
