# Deployment and CI/CD

This repository has two public components: a static web UI on Vercel and a FastAPI inference service on Render. Vercel forwards `/ready`, `/predict`, and API documentation requests to Render through the rewrites in `vercel.json`. The same UI also works directly on Render or locally.

- Vercel: https://prediction-customer-churn-mlops.vercel.app/
- Render: https://prediction-custormer-churn.onrender.com/ready
- Verified HTTP responses: [`evidence/live_verification.json`](evidence/live_verification.json)

## Model provenance

`deployment/champion.joblib` is exported from the local MLflow Registry alias `telco-churn@champion`, version **1**, run `213b22137f344a3dbb1098a9fbe2fe0c`. It contains the full preprocessing and Gradient Boosting pipeline plus the registered threshold `0.33`. The API reports model version `1` at `/ready` and in each prediction.

After a new offline training run and registration, export the current champion with:

```bash
python -m scripts.export_champion
MODEL_SOURCE=local LOCAL_MODEL_PATH=deployment/champion.joblib python -m pytest tests/test_deployment.py -q
```

Commit the exported artifact with the source changes. The deployment build does not retrain. Training and MLflow use local Docker; `render.yaml` installs only serving dependencies.

## Delivery path

1. Push to `main` on [GitHub](https://github.com/Tuancoolboy/Prediction-Custormer-Churn).
2. GitHub Actions runs the split, feature, UI, model and API tests in `.github/workflows/deploy-check.yml`.
3. After tests pass on `main`, GitHub Actions calls a Render Deploy Hook for the tested commit. Render checks `/ready` before making it live.
4. Vercel deploys the static UI from `src/serving/web` using `vercel.json` after its GitHub integration receives the push.
5. Verify `/ready` returns version `1`, then submit the form on Vercel and inspect its prediction.

The local stack and reported metrics are documented in [RUN_RESULTS.md](RUN_RESULTS.md). Machine-readable snapshots are in [`evidence/`](evidence/). Reproduce the full batch pipeline, MLflow registration, HTTP replay and monitoring with `sh scripts/run_stack.sh` when Docker Desktop is running.

The Render service was created from the public Git URL because this Render account has GitLab, but no GitHub connection. To activate the deploy job, copy the service's **Deploy Hook** URL from Render Settings and add it as the GitHub repository Actions secret `RENDER_DEPLOY_HOOK_URL`. Do not commit or paste the hook URL into source code. Then rerun the `CI - model and API` workflow on `main` or push a new commit. Until that secret is set, the workflow warns and skips Render deployment; Vercel continues deploying automatically.

## Runtime limits

Render's free service can sleep when idle. Prediction logs on its ephemeral filesystem are only for a live demo; durable monitoring requires external storage. Retraining, model export, and promotion are offline steps that must be run and reviewed before committing a new artifact.
