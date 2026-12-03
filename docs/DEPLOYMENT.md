# Phase 7 — Deployment

## Status
**Not deployed.** No hosting accounts/credentials are available in this environment. **No deployed URLs are claimed.** Scaffolding is provided; honest limitation. Acceptance: hosting limitations documented (not falsely claiming success).

## Provider options (free-tier, verify current limits)
- Backend: Render/Railway/Fly.io/Hugging Face Spaces. Needs Python 3.13, FastAPI/uvicorn, scikit-learn+XGBoost, **and the model artifact available**.
- Frontend: Vercel/Netlify/Cloudflare Pages/GitHub Pages static Vite build.
- Model artifact: `backend/artifacts/model_pipeline.joblib` is gitignored. For deployment, commit it deliberately after checking size/license OR upload it to provider storage OR run `python -m ml.training.run_phase1` in build command. Current free tiers may not reliably host ~model size + scikit-learn+XGBoost; if not, use a paid/always-on backend or document limitation. Do not claim free-tier reliability.
- Frontend calls deployed backend via `VITE_API_BASE_URL`. Backend `CORS_ORIGINS` set to deployed frontend origin. No secrets in repo or browser bundle. `.env` not committed; `.env.example` provided.

## Frontend build
```powershell
cd frontend; npm run build
```
Set `VITE_API_BASE_URL=https://your-api`. SPA rewrites `frontend/vercel.json`.

## Backend
```powershell
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```
Set env `CORS_ORIGINS`, `MODEL_*`. Health `/api/health`. `render.yaml` scaffold. Verify health/model-info/metrics/predict after deployment when accounts available. Requires `model_pipeline.joblib` available. 

## Secrets
Never commit `.env`, keys, real card data. 

## Post-deployment checklist (when accounts available)
[ ] backend health reachable [ ] model_info [ ] metrics [ ] predict [ ] batch [ ] frontend loads [ ] frontend->backend CORS [ ] prediction works [ ] no secrets in repo/browser [ ] record actual URLs/free-tier limitations.
