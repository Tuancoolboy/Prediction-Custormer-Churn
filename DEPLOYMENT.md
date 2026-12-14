# Render demo deployment

This deployment serves the FastAPI UI and a frozen, already trained churn model. Spark, training and the local MLflow Registry remain offline pipeline components; they do not run on Render.

## GitHub and Render

1. Push this project to `Tuancoolboy/Prediction-Custormer-Churn`.
2. In Render, create a **Blueprint** from that GitHub repository and select the `main` branch. Render reads `render.yaml` to create one free Python web service.
3. Render installs `requirements-deploy.txt`, starts FastAPI on `$PORT`, and checks `/ready`. The UI is at the service root URL; API documentation is at `/docs`.
4. The `Deploy checks` GitHub Action tests the bundled artifact and API. `autoDeployTrigger: checksPass` makes Render deploy changes to `main` only after GitHub checks pass.

The service uses `deployment/champion.joblib`, copied from the verified local artifact. A new MLflow `champion` version is **not** automatically exported to this file. To publish a new model, export and test a new artifact, then commit it. The model version returned by the API is `local-unregistered` to make this distinction explicit.

Render's free service can sleep when idle. Its filesystem is ephemeral, so `logs/predictions.jsonl` is for a live demo, not durable monitoring. For persistent logs or MLflow in production, use external storage and a separately hosted tracking service.
