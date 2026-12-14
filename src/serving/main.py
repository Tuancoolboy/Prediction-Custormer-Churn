import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
except ImportError:
    from src.monitoring.simple_metrics import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from src.serving.predictor import Predictor
from src.serving.schemas import Customer, Prediction

REQUESTS = Counter("churn_http_requests_total", "HTTP requests", ["path", "method", "status"])
LATENCY = Histogram("churn_http_request_duration_seconds", "HTTP latency", ["path"])
predictor = Predictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        predictor.load()
    except Exception as exc:
        print(f"Model load failed: {exc}")
    yield


app = FastAPI(title="Telco Churn API", lifespan=lifespan)
WEB_DIR = Path(__file__).resolve().parent / "web"
app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.middleware("http")
async def observe(request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        path = request.url.path
        REQUESTS.labels(path, request.method, str(status)).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {"status": "ready", "model_version": predictor.version}


def _predict(records):
    if predictor.model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    start = time.perf_counter()
    try:
        result = predictor.predict(records)
        predictor.log(records, result, (time.perf_counter() - start) * 1000)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Inference failed") from exc


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    return _predict([customer.model_dump()])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]):
    if not 1 <= len(customers) <= 100:
        raise HTTPException(status_code=422, detail="Batch size must be 1-100")
    return _predict([customer.model_dump() for customer in customers])


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
