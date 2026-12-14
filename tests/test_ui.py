from fastapi.testclient import TestClient
from src.serving.main import app


def test_fastapi_ui_serves_form_and_assets():
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert 'id="customer-form"' in page.text
        assert 'id="result-data"' in page.text
        assert client.get("/assets/style.css").status_code == 200
        script = client.get("/assets/app.js")
        assert script.status_code == 200
        assert 'fetch("/predict"' in script.text
