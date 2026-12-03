# FraudGuard AI — Command Guide

Complete commands to **set up, train, run, test, and build the whole project**.

- **App:** FraudGuard AI — credit-card fraud detection (academic prototype; not for real banking/financial decisions)
- **Backend:** FastAPI + saved scikit-learn pipeline (`Random Forest` v1.0.0), port **8000**
- **Frontend:** React + Vite + TypeScript, port **5173**
- **ML artifact:** `backend/artifacts/model_pipeline.joblib` (+ `model_metadata.json`, `evaluation_metrics.json`)
- **OS shell:** Windows **PowerShell** (commands below). Bash equivalents are noted where useful.

> Run every command from the repository root unless a `cd` says otherwise.
> Repo root on this machine: `D:\FraudGuard AI`. Replace with your own clone path.

---

## 0. Prerequisites

| Tool | Required | Notes |
|---|---|---|
| Windows PowerShell | 5.1+ or PowerShell 7 | Use `curl.exe` (not the `curl` alias) on Windows |
| Python | **3.11+** (project uses **3.13**, e.g. `py -3.13`) | Backend README records Python 3.13.17 on Windows |
| Node.js | **20+** (project uses Node **26.13.0**) | `node --version` |
| npm | 9+ (project uses **11.20.0**) | `npm --version` |
| Git | any recent | `git --version` |

Verify tooling:

```powershell
py -3.13 --version     # or: python --version
node --version
npm --version
git --version
```

### Dataset (raw CSV is NOT committed)

- Place the **Credit Card Fraud Detection** CSV at **`data/creditcard.csv`**
  (source: Kaggle `mlg-ulb/creditcardfraud`; verify the source/license yourself; no real cardholder data).
- Expected schema (31 columns): `Time`, `V1`–`V28`, `Amount`, `Class`; target `Class` 0 = legitimate, 1 = fraudulent.
- `.gitignore` excludes `data/*.csv`; see `data/README.md`.

Verify the dataset (from repo root, any Python with pandas, or the backend venv):

```powershell
python -c "import pandas as pd; df=pd.read_csv('data/creditcard.csv'); print(df.shape); print(df.columns.tolist()); print(df['Class'].value_counts())"
```

### PowerShell script-execution policy (if `Activate.ps1` is blocked)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Alternative without activation: call the venv interpreter directly, e.g. `.\backend\.venv\Scripts\python.exe ...`.

---

## 1. One-time setup (fresh clone)

### Backend

```powershell
cd backend
py -3.13 -m venv .venv                       # creates backend\.venv
.\.venv\Scripts\Activate.ps1                 # activate venv (PowerShell)
python -m pip install --upgrade pip
pip install -r requirements.txt              # pinned deps: fastapi, uvicorn, sklearn, xgboost, pytest, ruff, ...
Copy-Item .env.example .env                  # optional; defaults work locally
cd ..
```

### Frontend

```powershell
cd frontend
npm install                                  # uses package-lock.json
Copy-Item .env.example .env                  # optional
# .env contains: VITE_API_BASE_URL=http://localhost:8000
cd ..
```

### Model artifacts

The repo ships a trained pipeline at `backend/artifacts/model_pipeline.joblib`.
If it is missing, **rebuild it with the ML pipeline** (Section 4); the backend
returns **503** until the artifact + `model_metadata.json` + `evaluation_metrics.json` exist.

---

## 2. Run the whole project

Two processes are required. Open **two PowerShell terminals** (both from repo root).

### Terminal 1 — Backend API (http://localhost:8000)

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# or without activation:
# .\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Terminal 2 — Frontend (http://localhost:5173)

```powershell
cd frontend
npm run dev
```

### One command (starts both, separate windows)

```powershell
# from repo root
Start-Process powershell -ArgumentList '-NoExit','-Command',"Set-Location '$PWD\backend'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList '-NoExit','-Command',"Set-Location '$PWD\frontend'; npm run dev"
```

### URLs

| What | URL |
|---|---|
| Frontend app | http://localhost:5173 |
| API base | http://localhost:8000 |
| Health | http://localhost:8000/api/health |
| Model info | http://localhost:8000/api/model-info |
| Saved metrics | http://localhost:8000/api/metrics |
| Feature importance | http://localhost:8000/api/feature-importance |
| **Swagger UI** | http://localhost:8000/docs |
| OpenAPI JSON | http://localhost:8000/openapi.json |

Frontend pages: `/` Dashboard, `/fraud-detection`, `/model-comparison`, `/about`.
A non-sensitive **sample transaction loader** is built in (`frontend/public/samples/sample_transactions.json`).

### Built frontend (production preview)

```powershell
cd frontend
npm run build      # tsc -b && vite build  -> frontend/dist
npm run preview    # serve the build locally
```

---

## 3. Smoke test (verify it's running)

```powershell
# health + model + metrics
curl.exe -sS http://localhost:8000/api/health
curl.exe -sS http://localhost:8000/api/model-info
curl.exe -sS http://localhost:8000/api/metrics
curl.exe -sS http://localhost:8000/api/feature-importance
```

Prediction with a known sample (`fraud` / `legit` fixtures; 30 numeric features, exact order from `/api/model-info`):

```powershell
$sample = (Get-Content backend\tests\fixtures\sample_transactions.json -Raw | ConvertFrom-Json).legit
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/predict `
  -ContentType 'application/json' -Body ($sample | ConvertTo-Json)
```

Expected response shape:

```json
{
  "request_id": "...",
  "model_name": "Random Forest",
  "model_version": "1.0.0",
  "predicted_class": 0,
  "label": "Legitimate",
  "probability": 0.0,
  "threshold": 0.5,
  "disclaimer": "Academic prototype prediction; do not use as the sole basis for financial decisions."
}
```

Batch prediction (`POST /api/predict/batch`, `{ "transactions": [ {...}, {...} ] }`, max 1000):

```powershell
$fx = Get-Content backend\tests\fixtures\sample_transactions.json -Raw | ConvertFrom-Json
$body = @{ transactions = @($fx.legit, $fx.fraud) } | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/predict/batch -ContentType 'application/json' -Body $body
```

Backend-only smoke test in a terminal (no separate server needed) — full pytest suite includes API + integration tests, Section 5.

---

## 4. Rebuild the ML model pipeline (Phase 1)

Requires `data/creditcard.csv` and the backend venv. Run **from `backend/`** with the venv activated.
Order matters; artifacts are written to `backend/artifacts/`; reports to `reports/figures` and `reports/results`.

```powershell
cd backend
.\.venv\Scripts\Activate.ps1

# 1) Dataset inspection            -> reports/results/data_inspection.json
python -m ml.data.inspect

# 2) EDA plots + summary           -> reports/figures/*, reports/results/eda_summary.json
python -m ml.data.eda

# 3) Feature selection (3 methods) + train 5 classifiers + tune + evaluate + save artifact
#    Logistic Regression, Decision Tree, Random Forest, SVM (LinearSVC), XGBoost
#    Filter (mutual information) + wrapper (RFECV) + embedded (L1); no leakage; untouched test set
#    -> backend/artifacts/model_pipeline.joblib, model_metadata.json, evaluation_metrics.json
#    -> reports/results/{split_info,feature_selection*,baseline_cv_results,tuned_cv_results,validation_results,test_results,phase1_summary}.* 
python -m ml.training.run_phase1

# 4) Verify saved artifact reload + identical predictions -> reports/results/artifact_verification.json
python -m ml.evaluation.verify_artifact
```

> `run_phase1` is the long step (Random Forest tuning on ~170k rows; several minutes). Not needed to just run the app.

Then (re)start the backend (Section 2). Saved actual results: `reports/results/`, `docs/TECHNICAL_REPORT.md`, `docs/REPRODUCIBILITY.md`.

---

## 5. Run all tests + quality checks

### Backend (from `backend/`, venv activated)

```powershell
cd backend
.\.venv\Scripts\Activate.ps1

python -m pytest -q                          # all tests (API + integration + artifact); 21 passed
python -m pytest -q tests/test_api.py        # API tests only
python -m pytest -q tests/test_integration.py# end-to-end flow
python -m pytest -q tests/test_health.py     # health
python -m pytest -q --cov=app --cov-report=term   # coverage (pytest-cov installed)
python -m ruff check .                       # lint; "All checks passed!"
python -m ml.evaluation.verify_artifact      # reload artifact; same_predictions_after_reload=true
```

Config: `backend/pytest.ini`. Model-missing behavior is covered by tests.

### Frontend (from `frontend/`)

```powershell
cd frontend
npm test                 # vitest run; 5 passed
npm run test:watch       # watch mode
npm run lint             # eslint .; clean
npm run build            # tsc -b && vite build; (chunk-size warning only)
npx tsc -b               # type-check only
```

### Full check — everything (from repo root)

```powershell
# Backend
Push-Location backend
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ml.evaluation.verify_artifact
Pop-Location

# Frontend
Push-Location frontend
npm test
npm run lint
npm run build
Pop-Location
```

---

## 6. Configuration / environment variables

### Backend (`backend/.env`, copy from `backend/.env.example`; `.env` not committed)

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `FraudGuard AI API` | API title |
| `APP_VERSION` | `0.1.0` | API version |
| `ENV` | `development` | environment name |
| `API_HOST` | `0.0.0.0` | informational; actual bind via `uvicorn --host` |
| `API_PORT` | `8000` | informational; actual port via `uvicorn --port` |
| `CORS_ORIGINS` | `http://localhost:5173` | comma-separated allowed origins (frontend) |
| `MODEL_ARTIFACT_PATH` | `artifacts/model_pipeline.joblib` | model path (relative to `backend/`) |
| `MODEL_METADATA_PATH` | `artifacts/model_metadata.json` | metadata path |
| `METRICS_PATH` | `artifacts/evaluation_metrics.json` | saved metrics path |
| `LOG_LEVEL` | `INFO` | logging level |

### Frontend (`frontend/.env`, copy from `frontend/.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8000` | backend base URL |

> `VITE_*` values are exposed in the browser bundle — **no secrets**. No secrets are needed to run this app.

---

## 7. API reference (summary)

All under `/api`. Full schemas: `docs/API.md`, Swagger `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | status + model loaded/name/version/error |
| GET | `/api/model-info` | model name/version, target mapping, threshold, 30-feature order, notes |
| POST | `/api/predict` | one transaction -> predicted class, label, probability, disclaimer |
| POST | `/api/predict/batch` | `{transactions: [...]}` (max 1000) -> list of predictions |
| GET | `/api/metrics` | saved real evaluation metrics (from `evaluation_metrics.json`) |
| GET | `/api/feature-importance` | `model.feature_importances_` (Random Forest) |

**Predict payload:** exactly the 30 numeric features `Time`, `V1`–`V28`, `Amount` (order not required in JSON; **names must match**; no extra fields; **no NaN/Infinity**; no `Class`). Errors: `422` validation, `503` model not loaded, `404` metrics missing.

---

## 8. Stop / clean up

```powershell
# stop servers: Ctrl+C in each terminal, or:
Get-NetTCPConnection -LocalPort 8000,5173 -State Listen -ErrorAction SilentlyContinue |
  ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }

# remove build/test caches (safe; regenerated)
Remove-Item -Recurse -Force frontend\node_modules\.vite -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force frontend\dist -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force backend\.pytest_cache, .pytest_cache -ErrorAction SilentlyContinue
```

Do **not** delete `backend/artifacts/model_pipeline.joblib` unless you rebuild it (Section 4).

---

## 9. Troubleshooting

See `docs/TROUBLESHOOTING.md`. Common issues:

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` (PowerShell policy) | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, or skip activation and use `.\.venv\Scripts\python.exe` |
| `uvicorn: command not found` | run inside venv: `.\.venv\Scripts\python.exe -m uvicorn app.main:app ...` |
| API `503 Model is not loaded` | run Section 4 to build `backend/artifacts/model_pipeline.joblib` + `model_metadata.json`; check `MODEL_ARTIFACT_PATH`; see `/api/health` `model_error` |
| API `404 Saved evaluation metrics are not available` | `evaluation_metrics.json` missing — rebuild via `python -m ml.training.run_phase1` |
| Frontend can't reach backend / CORS | start backend on :8000; `VITE_API_BASE_URL=http://localhost:8000`; `CORS_ORIGINS=http://localhost:5173`; restart Vite after `.env` change |
| `422` on predict | all 30 features present, numeric, finite, no extra fields; names match `/api/model-info` |
| Port in use | `Stop-Process` on the listener (Section 8) or change `--port` / `VITE_API_BASE_URL` |
| Dataset missing | place `data/creditcard.csv`; verify schema (Section 0) |
| `curl` returns HTML/odd output on Windows | use `curl.exe`, or `Invoke-RestMethod` |

---

## 10. Project documentation

- `README.md` — overview & status · `command.md` — **this command guide**
- `docs/REPRODUCIBILITY.md` — environment, seeds, exact Phase-1 commands
- `docs/API.md` — API · `docs/TROUBLESHOOTING.md` — issues
- `docs/TECHNICAL_REPORT.md` — ML methods/results · `docs/USER_MANUAL.md` — app usage
- `docs/DEPLOYMENT.md` — hosting notes (not deployed) · `docs/QA_CHECKLIST.md` · `docs/FINAL_VERIFICATION.md`
- `docs/PHASE4_RESULTS.md` — integration results · `reports/results/phase1_summary.md` — actual model scores
- `backend/README.md`, `frontend/README.md`, `data/README.md`
- `mvp.md`, `phases.md` — MVP spec & phase plan (also under `docs/MVP.md`, `docs/PHASES.md`)

---

*Academic prototype only. Not for production banking, payment authorization, or real-time fraud blocking. No real cardholder data.*
