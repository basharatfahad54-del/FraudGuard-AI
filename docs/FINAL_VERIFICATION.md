# Phase 8 — Final Verification and Handover

## Commands run (actual)
Backend (`cd backend; .\.venv\Scripts\Activate.ps1`):
```
python -m pytest -q                         # 21 passed
python -m ruff check .                      # All checks passed
python -m ml.evaluation.verify_artifact     # same_predictions_after_reload=true
```
Frontend (`cd frontend`):
```
npm run test -- --run                       # 5 passed
npm run lint                                # clean
npm run build                               # tsc + vite build passed (chunk-size warning only)
```
Git hygiene: `git status`, `git check-ignore` (model/csv/.venv/node_modules/.env ignored), secret scan (no secrets). 

## Final acceptance criteria
- [x] Five required models trained and compared. (LR, DT, RF, SVM/LinearSVC, XGBoost)
- [x] Three or more feature-selection methods evaluated. (MI filter, RFECV wrapper, L1 embedded + baseline)
- [x] Feature engineering documented. (RobustScaler, log1p considered; docs)
- [x] Hyperparameter tuning and cross-validation completed. (RandomizedSearchCV cv=3 train-only; baseline 3-fold)
- [x] Final test metrics and error analysis generated. (actual test_results + CM; FP/FN)
- [x] Complete fitted pipeline saved and reload-tested. (model_pipeline.joblib + verify_artifact)
- [x] FastAPI backend implemented and tested. (21 tests)
- [x] React + Vite frontend implemented and tested. (5 tests; lint/build)
- [x] End-to-end integration verified. (test_integration + docs/PHASE4_RESULTS.md)
- [x] README, technical report and user manual completed. (`README`, `docs/TECHNICAL_REPORT.md`, `docs/USER_MANUAL.md`, `docs/API.md`)
- [x] Presentation/demo materials prepared. (`docs/PRESENTATION.md`, `docs/DEMO_SCRIPT.md`)
- [x] Deployment tested, or hosting limitations documented. (not deployed; `docs/DEPLOYMENT.md`)
- [x] Repository checked for secrets and unintended data files. (gitignore + scan; raw CSV + model gitignored)

## Known limitations (honest)
- Academic prototype; not for real banking/payment; no fabricated results.
- Single stratified split/seed=42; temporal drift not evaluated.
- SVM = LinearSVC; no probability calibration added.
- Deployment not performed (no accounts); model artifact gitignored and must be provided to hosting.
- No screenshots fabricated; EDA plots in `reports/figures/`.
- Dataset license/instructor approval must be confirmed by user.

## Demo flow
1. problem/dataset 2. imbalance/EDA 3. preprocessing + 3 feature selection 4. 5 algorithms + tuning 5. actual test metrics + CM 6. open React 7. submit transaction sample 8. limitations/future. `docs/DEMO_SCRIPT.md`.
