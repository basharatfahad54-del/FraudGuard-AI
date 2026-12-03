"""Phase 4 integration tests: deterministic, no retraining, CORS, end-to-end."""

from __future__ import annotations


FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


def _features(client, sample_transactions):
    return sample_transactions["legit"]


def test_end_to_end_prediction_flow(client, sample_transactions):
    # model loaded
    assert client.get("/api/health").json()["model_loaded"] is True
    info = client.get("/api/model-info").json()
    assert info["feature_schema"]["order"] == FEATURE_NAMES
    assert client.get("/api/metrics").status_code == 200
    # submit transaction -> call API -> load model -> display result contract
    r = client.post("/api/predict", json=_features(client, sample_transactions))
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in (0, 1)
    assert body["label"] in ("Legitimate", "Potentially fraudulent")
    assert body["disclaimer"]


def test_deterministic_same_input(client, sample_transactions):
    payload = _features(client, sample_transactions)
    a = client.post("/api/predict", json=payload).json()
    b = client.post("/api/predict", json=payload).json()
    assert a["predicted_class"] == b["predicted_class"]
    assert a["probability"] == b["probability"]
    assert a["label"] == b["label"]


def test_prediction_does_not_retrain(client, sample_transactions, app):
    service = app.state.model_service
    pipeline_before = service.pipeline
    client.post("/api/predict", json=_features(client, sample_transactions))
    client.post("/api/predict/batch", json={"transactions": [_features(client, sample_transactions)]})
    assert service.pipeline is pipeline_before


def test_cors_allowed_origin(client, sample_transactions):
    r = client.options(
        "/api/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert r.status_code in (200, 204)
    assert r.headers.get("access-control-allow-origin") in ("http://localhost:5173", "*")


def test_malformed_json_rejected(client):
    r = client.post("/api/predict", content="{not-json", headers={"Content-Type": "application/json"})
    assert r.status_code in (400, 422)
