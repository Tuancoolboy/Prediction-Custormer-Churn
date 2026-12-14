FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip check && python -c "from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore; from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore"
COPY . .
