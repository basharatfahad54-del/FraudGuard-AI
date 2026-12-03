from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.model_service import ModelService

FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "Random Forest"


def test_model_info(client):
    r = client.get("/api/model-info")
    assert r.status_code == 200
    body = r.json()
    assert body["feature_schema"]["count"] == 30
    assert body["feature_schema"]["order"] == FEATURE_NAMES
    assert body["model_version"]


def test_metrics_endpoint(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert body["best_model"] == "Random Forest"
    assert "test" in body and "tuning" in body


def test_feature_importance_endpoint(client):
    r = client.get("/api/feature-importance")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert len(body["features"]) == 30
    assert body["features"][0]["importance"] >= body["features"][-1]["importance"]


def test_predict_legit_example(client, sample_transactions):
    r = client.post("/api/predict", json=sample_transactions["legit"])
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in (0, 1)
    assert body["label"] in ("Legitimate", "Potentially fraudulent")
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_name"] == "Random Forest"
    assert body["request_id"]


def test_predict_fraud_example(client, sample_transactions):
    r = client.post("/api/predict", json=sample_transactions["fraud"])
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == 1
    assert body["label"] == "Potentially fraudulent"


def test_predict_missing_field(client, sample_transactions):
    payload = dict(sample_transactions["legit"])
    payload.pop("V14")
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 422


def test_predict_extra_field(client, sample_transactions):
    payload = dict(sample_transactions["legit"])
    payload["CardNumber"] = "4111111111111111"
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 422


def test_predict_invalid_type(client, sample_transactions):
    payload = dict(sample_transactions["legit"])
    payload["V1"] = "not-a-number"
    r = client.post("/api/predict", json=payload)
    assert r.status_code == 422


def test_predict_nan(client, sample_transactions):
    payload = dict(sample_transactions["legit"])
    payload["V1"] = float("nan")
    raw = json.dumps(payload)  # Python emits NaN token
    r = client.post("/api/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code in (422, 400)


def test_predict_infinity(client, sample_transactions):
    payload = dict(sample_transactions["legit"])
    payload["Amount"] = float("inf")
    # send explicit Infinity token
    raw = json.dumps(payload).replace("Infinity", "Infinity")
    r = client.post("/api/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code in (422, 400)


def test_predict_batch(client, sample_transactions):
    payload = {"transactions": [sample_transactions["legit"], sample_transactions["fraud"]]}
    r = client.post("/api/predict/batch", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2


def test_predict_batch_oversized(client, sample_transactions):
    payload = {"transactions": [sample_transactions["legit"]] * 101}
    r = client.post("/api/predict/batch", json=payload)
    assert r.status_code == 422


def test_predict_batch_empty(client):
    r = client.post("/api/predict/batch", json={"transactions": []})
    assert r.status_code == 422


def test_model_artifact_unavailable(tmp_path):
    app = create_app()
    app.state.model_service = ModelService(
        artifact_path=tmp_path / "missing.joblib",
        metadata_path=tmp_path / "missing.json",
        metrics_path=tmp_path / "missing_metrics.json",
    )
    app.state.model_service.load()
    assert app.state.model_service.loaded is False

    client = TestClient(app, raise_server_exceptions=False)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False

    features = {name: 0.0 for name in FEATURE_NAMES}
    pred = client.post("/api/predict", json=features)
    assert pred.status_code == 503
