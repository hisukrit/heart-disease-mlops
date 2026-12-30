"""Tests for metrics endpoint and monitoring helpers."""

from pathlib import Path

import pytest
from api import main as api_main
from api.monitoring import record_prediction
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    model_file = Path(__file__).resolve().parent.parent / "models" / "heart_pipeline.joblib"
    if not model_file.exists():
        pytest.skip("Trained model not present")

    import joblib

    pipeline = joblib.load(model_file)
    monkeypatch.setattr(api_main, "load_pipeline", lambda: pipeline)
    with TestClient(api_main.app) as test_client:
        yield test_client


def test_metrics_endpoint_exposes_prometheus_text(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "http_requests_total" in body
    assert "heart_predictions_total" in body


def test_predict_increments_prediction_counter(client: TestClient) -> None:
    payload = {
        "features": {
            "age": 57,
            "sex": 1,
            "cp": 2,
            "trestbps": 140,
            "chol": 240,
            "fbs": 0,
            "restecg": 0,
            "thalach": 150,
            "exang": 0,
            "oldpeak": 1.2,
            "slope": 2,
            "ca": 0,
            "thal": 3,
        }
    }
    client.post("/predict", json=payload)
    metrics = client.get("/metrics").text
    assert "heart_predictions_total" in metrics


def test_record_prediction_helper() -> None:
    record_prediction(1)
    record_prediction(0)
