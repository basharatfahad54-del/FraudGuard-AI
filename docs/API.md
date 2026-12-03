# FraudGuard AI API Documentation

FastAPI + Pydantic. Interactive docs are served automatically at `/docs` (Swagger UI) and `/redoc`. OpenAPI JSON at `/openapi.json`.

## Base URL
- Local: `http://localhost:8000`
- Frontend env: `VITE_API_BASE_URL`

## CORS
`CORS_ORIGINS` env (comma-separated). Default `http://localhost:5173`. Configure the deployed frontend origin.

## Authentication
No auth in this academic prototype. No real card data accepted. API keys must not be added without secure design.

## Feature schema (exact, ordered)
30 required numeric fields; extra fields rejected; missing fields rejected; non-finite rejected:
`Time, V1, V2, V3, V4, V5, V6, V7, V8, V9, V10, V11, V12, V13, V14, V15, V16, V17, V18, V19, V20, V21, V22, V23, V24, V25, V26, V27, V28, Amount`

- `Time` seconds since first transaction in dataset (>=0)
- `V1`-`V28` anonymized PCA features
- `Amount` transaction amount (>=0)

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | health + model_loaded status |
| GET | `/api/model-info` | model name/version, feature order, target mapping, threshold, training date |
| POST | `/api/predict` | predict one transaction |
| POST | `/api/predict/batch` | predict list (1-100 transactions) |
| GET | `/api/metrics` | saved actual evaluation metrics |
| GET | `/api/feature-importance` | feature importance if supported |

## POST /api/predict
Request: TransactionFeatures JSON. Response:
```json
{
  "request_id": "62b5885108a643fb92043f607cdbbca1",
  "model_name": "Random Forest",
  "model_version": "1.0.0",
  "predicted_class": 0,
  "label": "Legitimate",
  "probability": 0.0,
  "threshold": 0.5,
  "disclaimer": "Academic prototype prediction; do not use as the sole basis for financial decisions."
}
```
Example request: see `backend/tests/fixtures/sample_transactions.json` (non-sensitive anonymized dataset rows). A clearly labeled frontend copy is `frontend/public/samples/sample_transactions.json`.

## POST /api/predict/batch
Request: `{ "transactions": [ TransactionFeatures, ... ] }` min=1 max=100. Response `{request_id, count, predictions}`. Oversized -> 422.

## Errors
- 422 invalid/missing/extra/non-numeric/NaN/inf/finite/range/malformed JSON/oversized batch
- 503 model artifact unavailable/incompatible or model not loaded
- 404 metrics unavailable
- 4xx helpful `detail`
Validation error payloads are sanitized (non-finite values converted to strings).

## Model artifact
`backend/artifacts/model_pipeline.joblib` loaded once at startup; predictions never retrain. Metadata `model_metadata.json`; metrics `evaluation_metrics.json`.

## Logging
Structured JSON logs; no sensitive transaction payloads logged. X-Request-ID response header.
