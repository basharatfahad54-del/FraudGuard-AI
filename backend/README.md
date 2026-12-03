# FraudGuard AI — Backend

FastAPI backend and ML pipeline for FraudGuard AI.

## Setup

Requires Python 3.11+ (developed with Python 3.13 on Windows).

```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Environment

Copy `.env.example` to `.env` when available and set required values. Do not commit `.env`.

## Run API (after Phase 2)

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

## Tests

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest -q
```

## ML

Training/evaluation code lives under `ml/`. Generated model artifacts are written to `artifacts/` and are gitignored by default.
