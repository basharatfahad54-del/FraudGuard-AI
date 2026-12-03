# FraudGuard AI — Frontend

React + Vite + TypeScript frontend for FraudGuard AI.

## Setup

Requires Node.js 20+ (developed with Node v26.13.0).

```powershell
cd frontend
npm install
```

## Environment

Copy `.env.example` to `.env` and set:

```text
VITE_API_BASE_URL=http://localhost:8000
```

Do not put secrets in `VITE_*` variables; they are exposed to the browser.

## Run

```powershell
npm run dev
```

## Build / Test / Lint

```powershell
npm run build
npm run test
npm run lint
```
