# Reproducibility Notes — FraudGuard AI

## Environment (recorded)
- OS: Windows (win32)
- Python: 3.13.17 (project venv)
- Node: v26.13.0, npm 11.20.0
- Key Python packages: see `backend/requirements.txt` (pinned). Installed in `backend/.venv`.

## Randomness / seeds
- `RANDOM_STATE = 42` used for splits, CV shuffles, model random_state, SMOTE, and RandomizedSearchCV.

## Data
- Expected: `data/creditcard.csv` (Kaggle Credit Card Fraud Detection schema: Time, V1-V28, Amount, Class).
- Verified shape at run: 284,807 × 31; missing 0; duplicates 1,081; Class 0=284,315, 1=492.
- Duplicates removed before splitting to prevent identical-row leakage across splits.

## Split strategy
- Stratified random 60/20/20 (train/val/test), `random_state=42`.
- Test set untouched until final evaluation. Validation used for threshold analysis/model selection.
- Time-aware split considered (Time is sequential) but not used; documented as limitation.

## Leakage prevention
- All learned preprocessing (`RobustScaler` on Time/Amount) fit on training data only via sklearn Pipeline.
- Feature selection methods fit on training data only.
- SMOTE (controlled experiment) used only inside `imblearn.pipeline.Pipeline` during training/CV; never applied to validation/test.
- Hyperparameter tuning used CV on training data only (`RandomizedSearchCV`, cv=3, scoring=average_precision).

## Models and tuning
- Required models: Logistic Regression, Decision Tree, Random Forest, SVM (implemented as LinearSVC for 284k-row feasibility), XGBoost.
- Scoring: `average_precision` (PR-AUC) for imbalance-aware model selection.
- Search: `RandomizedSearchCV`, n_iter=5, cv=3, random_state=42.

## Artifacts
- `backend/artifacts/model_pipeline.joblib` — full fitted inference pipeline (preprocessing + classifier).
- `backend/artifacts/model_metadata.json` — feature names/order, target mapping, threshold info, version/date.
- `backend/artifacts/evaluation_metrics.json` — actual generated metrics.
- Verify with: `python -m ml.evaluation.verify_artifact` (from `backend/`).

## Limitations
- Academic prototype; not for production banking/fraud decisions.
- Single split/seed; temporal drift not evaluated.
- LinearSVC uses decision_function scores (rank-based AUC metrics valid; probability calibration not added).