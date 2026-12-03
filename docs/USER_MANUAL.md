# FraudGuard AI — User Manual

## Prerequisites
- Python 3.13, Node 26+/npm
- Dataset `data/creditcard.csv` (see `data/README.md`; confirm license/approval)
- Model artifact `backend/artifacts/model_pipeline.joblib` + metadata (generate Phase 1 or use provided generated artifact; not committed raw)

## Install
```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
```powershell
cd frontend
npm install
```

## (Re)generate model artifacts (Phase 1)
```powershell
cd backend; .\.venv\Scripts\Activate.ps1
python -m ml.data.inspect
python -m ml.data.eda
python -m ml.training.run_phase1
python -m ml.evaluation.verify_artifact
```

## Run backend
```powershell
cd backend; .\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Health: `http://localhost:8000/api/health`; docs `http://localhost:8000/docs`.

## Run frontend
```powershell
cd frontend
# create .env with VITE_API_BASE_URL=http://localhost:8000
npm run dev
```
Open `http://localhost:5173`.

## Using the app
1. **Dashboard** — dataset size/class distribution, model name/version, API status, actual test charts. Academic prototype notice.
2. **Fraud Detection** —
   - Enter 30 numeric fields: `Time`, `V1`-`V28`, `Amount`. V1-V28 are anonymized PCA components. No real card numbers/sensitive details.
   - Required finite numeric; `Time`/`Amount` >=0. Validation messages shown; API errors shown; loading indicator.
   - **Load sample (legitimate)** / **Load sample (fraudulent)** — clearly labeled non-sensitive anonymized dataset examples. **Clear**.
   - Submit -> result **Legitimate** or **Potentially fraudulent**, probability (if backend supplies valid score), threshold, model/version, request id, disclaimer.
3. **Model Comparison** — 5 models; actual baseline CV + tuned CV + untouched test metrics; charts/tables; “Not available” if missing; accuracy-misleading note.
4. **About** — problem, dataset source/license note, target labels, algorithms, stack, limitations.

## Disclaimers
- Predictions can be wrong; do not use as sole basis for real financial decisions.
- Academic prototype; no live payment integration; no real card data; no regulatory compliance.

## Troubleshooting
See `docs/TROUBLESHOOTING.md`. Common: backend not running / wrong `VITE_API_BASE_URL`; model artifact missing (run Phase 1; 503); CORS (set `CORS_ORIGINS=http://localhost:5173`); invalid input (422).

## Screenshots
No screenshots are fabricated. EDA/model plots are in `reports/figures/`. UI screenshots can be captured from the running app.
