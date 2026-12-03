# Troubleshooting

## Backend won't start / model unavailable
- Confirm `backend/artifacts/model_pipeline.joblib` and `model_metadata.json` exist. Run Phase 1 `python -m ml.training.run_phase1`. 
- `MODEL_ARTIFACT_PATH`/`MODEL_METADATA_PATH`/`METRICS_PATH` env; relative to `backend/`. 
- Health `model_loaded=false` + `model_error` indicates clear startup/load error; predict returns 503. Artifact incompatible (wrong pipeline/feature count) -> load_error.

## Frontend can't reach API
- Backend running on :8000? `VITE_API_BASE_URL=http://localhost:8000` (no trailing slash; `.env`, not committed; `.env.example` provided). 
- CORS: backend `CORS_ORIGINS` must include `http://localhost:5173`. 
- Malformed API responses -> error state; backend offline -> `Cannot reach API...`. 

## 422 invalid input
- All 30 fields required; no extra fields (e.g. CardNumber rejected); numeric finite; no NaN/Infinity; `Time`/`Amount`>=0; batch 1-100. 
- Malformed JSON rejected.

## Metrics not available
`/api/metrics` 404 if `evaluation_metrics.json` missing; UI shows Not available. Regenerate Phase 1.

## Tests
Backend `cd backend; .\.venv\Scripts\python.exe -m pytest -q`; frontend `cd frontend; npm run test -- --run; npm run lint; npm run build`. 

## No console errors / no retraining
Predictions never trigger training. Check browser console + backend logs. 
