# FraudGuard AI — Intelligent Credit Card Fraud Detection System

FraudGuard AI is an academic prototype for detecting potentially fraudulent credit card transactions using supervised machine learning. It combines a reproducible ML pipeline, a FastAPI backend, a React + Vite frontend, and a **Streamlit** app (`streamlit_app.py`) ready for **Streamlit Community Cloud**.

> **Academic prototype notice:** This project is for educational purposes only. Predictions are not guaranteed and must not be used as the sole basis for real banking, payment authorization, or fraud decisions.

## Project Status

| Phase | Description | Status |
|---|---|---|
| 0 | Repository inspection and project setup | Complete |
| 1 | ML model build and validation | Complete |
| 2 | Python backend API | Complete |
| 3 | React + Vite frontend | Complete |
| 4 | Full integration and testing | Complete |
| 5 | UI polish, accessibility, QA | Complete |
| 6 | Documentation and academic report | Complete |
| 7 | Deployment | Scaffolded; not deployed (see docs/DEPLOYMENT.md) |
| 8 | Final verification and handover | Complete (deployment not performed) |
| 9 | Streamlit UI + Streamlit Community Cloud packaging | Added (`streamlit_app.py`, root `requirements.txt`, `.streamlit/config.toml`) |

## Repository Structure

```text
FraudGuard-AI/
├── streamlit_app.py         # Streamlit app (Streamlit Community Cloud entry point)
├── requirements.txt         # Root deps for Streamlit Cloud (streamlit + exact ML pins)
├── .streamlit/
│   └── config.toml          # Clean dark / modern FraudGuard AI theme
├── backend/                 # FastAPI app, ML code, tests, artifacts
│   ├── app/                 # API, core config, schemas, services (reused by Streamlit)
│   ├── ml/                  # Data prep, features, training, evaluation (UNCHANGED)
│   ├── artifacts/           # Model pipeline + metadata + metrics (read-only; shipped for Cloud)
│   │   ├── model_pipeline.joblib      # Trained artifact (committed; NOT ignored)
│   │   ├── model_metadata.json        # 30 feature names, threshold, target mapping
│   │   ├── evaluation_metrics.json    # CV / validation / test / threshold analysis
│   │   └── feature_selection.json     # Feature-selection analysis output
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── frontend/                # React + Vite UI
│   ├── src/
│   └── README.md
├── data/                    # Dataset placement instructions (raw CSV gitignored)
├── reports/                 # Generated figures + evaluation results (kept intact)
│   ├── figures/             # Saved PNG charts
│   └── results/             # CSV/JSON/MD reports
├── docs/                    # Project documents (MVP, phases, deployment)
├── mvp.md
├── phases.md
└── README.md
```

## Environment (recorded at setup)

- Python: 3.13.17 (`py --version` reports 3.15.2 also installed; project uses Python 3.13)
- Node.js: v26.13.0
- npm: 11.20.0
- Git: 2.56.0.windows.4
- OS: Windows (win32)

## Dataset

Expected file: `data/creditcard.csv` (Credit Card Fraud Detection dataset).
The raw dataset is **not committed** by default. See [`data/README.md`](data/README.md) for placement and verification instructions. The Streamlit app does **not** require the raw CSV — it reads the saved artifacts in `backend/artifacts/` and `reports/`; `data/creditcard.csv` is only used opportunistically to seed preset samples when present locally.

**Important:** Confirm dataset license/usage terms and instructor approval before treating it as final for submission.

## Quick Start

**Full command guide:** see [`command.md`](command.md) — one document with every command to set up, run (backend + frontend), rebuild the ML model, and test the whole project.

### Backend

```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

## Run & Deploy with Streamlit

The Streamlit app (`streamlit_app.py`) reuses the **unchanged** ML pipeline and saved artifacts — it never modifies `backend/ml/`, `backend/artifacts/`, or `reports/`, and it does **not** retrain the model. It reuses `backend.app.services.model_service.ModelService` + `backend.app.schemas.transaction.TransactionFeatures` for inference/validation, loads `backend/artifacts/model_pipeline.joblib`, `model_metadata.json`, `evaluation_metrics.json`, `feature_selection.json` via `@st.cache_resource`, and renders `reports/results/` + `reports/figures/`.

### Local

```powershell
# from repository root (use the existing backend venv or any Python 3.13 env)
python -m venv .venv                 # optional fresh env
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt      # streamlit + exact ML pins
streamlit run streamlit_app.py
```

Or reuse the project backend venv:

```powershell
.\backend\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open `http://localhost:8501`. The app has four tabs: **Single Transaction**, **Batch CSV Scoring**, **Model Performance & EDA**, **About & Methodology**. Theme config is read from `.streamlit/config.toml`.

> You do **not** need to run the FastAPI backend for the Streamlit app. (You can still run `uvicorn app.main:app` from `backend/` for the original React + API stack.)

### Streamlit Community Cloud

1. **Commit model artifacts to GitHub.** The trained artifact must be pushed. `.gitignore` already re-includes it, but verify nothing ignores it:

   ```powershell
   git check-ignore backend/artifacts/model_pipeline.joblib   # must print NOTHING (exit 1)
   ```

   Committed (read-only) inputs for Cloud:
   - `backend/artifacts/model_pipeline.joblib`
   - `backend/artifacts/model_metadata.json`
   - `backend/artifacts/evaluation_metrics.json`
   - `backend/artifacts/feature_selection.json`
   - `reports/figures/*.png`, `reports/results/*`, `.streamlit/config.toml`

   The raw dataset `data/creditcard.csv` is **not** required and is **not** committed.

2. **Push** `streamlit_app.py`, root `requirements.txt`, `.streamlit/config.toml`, `backend/`, `reports/` to GitHub. Keep `backend/ml/`, `backend/artifacts/`, `reports/` intact.

3. **Deploy** at [https://share.streamlit.io](https://share.streamlit.io):
   - Repository: your FraudGuard AI repo
   - Branch: `main`
   - **Main file path:** `streamlit_app.py`
   - Python version: 3.13 (recommended)
   - Requirements file: root `requirements.txt` (auto-detected)

   Streamlit Cloud installs `requirements.txt`, reads `.streamlit/config.toml`, and runs `streamlit run streamlit_app.py`. No secrets are required for the prototype. The original FastAPI service is not started.

4. **Sanity check** (also runnable locally):

   ```powershell
   python -c "import streamlit_app; s=streamlit_app.get_model_service(); print(s.model_name, s.threshold); print(s.predict({f:(0.0) for f in s.feature_names}))"
   ```

### Troubleshooting: "missing required model packages: sklearn, scipy, joblib"

That message comes from `streamlit_app.py:missing_inference_modules()` and means the **build**
environment did not have the inference packages installed. The app deliberately never
`pip install`s at runtime (that exceeds the free-tier memory limit), so fix the build:

1. Confirm **root** `requirements.txt` exists next to `streamlit_app.py` and contains
   `scikit-learn`, `scipy`, and `joblib` (the import name is `sklearn`, the package is
   `scikit-learn`).
2. In **Manage app → Settings → Python version**, select **3.13**, and confirm
   repo/branch/main file are `basharatfahad54-del/FraudGuard-AI` / `main` / `streamlit_app.py`.
3. Click **Manage app → Reboot**. Wait for the rebuild and check **Manage app → Logs** for
   any pip/uv build error before the app starts.
4. If the logs show an install failure, the pins and the selected Python version disagree.
   The exact stack in `requirements.txt` (`scikit-learn==1.6.1`, `scipy==1.15.2`,
   `numpy==2.2.5`, `pandas==2.2.3`, `joblib==1.4.2`) supports CPython 3.10-3.13. The
   artifact was serialized with **scikit-learn 1.6.1**; do not change that pin without
   retraining.

## Phase 1 — ML Reproduction

Run from `backend/` with the venv activated:

```powershell
# 1) Dataset inspection
.\.venv\Scripts\python.exe -m ml.data.inspect

# 2) EDA plots + summary
.\.venv\Scripts\python.exe -m ml.data.eda

# 3) Feature selection, training, tuning, evaluation, artifact saving
.\.venv\Scripts\python.exe -m ml.training.run_phase1

# 4) Verify saved artifact reload/prediction consistency
.\.venv\Scripts\python.exe -m ml.evaluation.verify_artifact
```

> The ML pipeline is **not** retrained or modified by the Streamlit app. These commands are documented for reproducibility of the already-saved artifacts; nothing in `backend/ml/` or `backend/artifacts/` needs to change to run `streamlit_app.py`.

Generated outputs (actual run):
- Plots: `reports/figures/`
- Results: `reports/results/` (`data_inspection.json`, `eda_summary.json`, `split_info.json`, `feature_selection*.json/csv`, `baseline_cv_results.csv`, `tuned_cv_results.csv`, `validation_results.csv`, `test_results.csv`, `artifact_verification.json`, `phase1_summary.md`)
- Model artifacts: `backend/artifacts/model_pipeline.joblib`, `model_metadata.json`, `evaluation_metrics.json`, `feature_selection.json` (all **read-only**; `model_pipeline.joblib` is committed and **not** gitignored for Streamlit Cloud)

See `docs/REPRODUCIBILITY.md` for environment and experiment configuration.

Detailed instructions: [`backend/README.md`](backend/README.md), [`frontend/README.md`](frontend/README.md).

## Technology Stack

- **ML:** Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, matplotlib, seaborn, Joblib
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** React, Vite, TypeScript, React Router, Recharts
- **Streamlit app:** Streamlit (+ optional Plotly); `streamlit_app.py` + `.streamlit/config.toml`; **Streamlit Community Cloud**
- **Testing:** pytest, Vitest, Testing Library

## Repository

GitHub: https://github.com/basharatfahad54-del/FraudGuard-AI
