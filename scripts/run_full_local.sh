#!/bin/sh
# Run this in a normal terminal from the repository root when this agent's
# sandbox cannot access PyPI or local sockets.
set -eu
cd "$(dirname "$0")/.."
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.data.spark_processing
python -m src.data.split
python -m src.models.train --config configs/train.yaml
python -m src.models.evaluate --config configs/train.yaml
python -m src.models.register --config configs/train.yaml
python -m scripts.export_champion --db mlflow.db
MODEL_SOURCE=local LOCAL_MODEL_PATH=deployment/champion.joblib python -m pytest tests/test_deployment.py -q
MODEL_SOURCE=mlflow PREDICTION_LOG=logs/registry_replay.jsonl python -m scripts.replay_test
python -m src.monitoring.drift --logs logs/registry_replay.jsonl
python -m src.monitoring.drift --logs logs/registry_replay.jsonl --simulate-shift
python -m src.models.explain
python -m pytest tests -q
