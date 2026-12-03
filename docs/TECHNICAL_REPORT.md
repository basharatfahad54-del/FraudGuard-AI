# FraudGuard AI — Technical Report

## 1. Introduction
FraudGuard AI is an academic credit card fraud detection prototype. It classifies transactions as legitimate (`Class=0`) or potentially fraudulent (`Class=1`) using supervised ML. Not for production banking/payment authorization.

## 2. Problem Statement
Fraudulent credit card transactions cause financial loss. A supervised classifier trained on historical anonymized transaction data can flag likely fraud. Class imbalance makes accuracy inadequate; precision/recall/F1/ROC-AUC/PR-AUC and confusion matrix are required.

## 3. Dataset
Credit Card Fraud Detection (Kaggle mlg-ulb/creditcardfraud source documented; confirm license/instructor approval). Verified actual file `data/creditcard.csv`:
- 284,807 rows × 31 cols; `Time,V1..V28,Amount,Class`
- dtypes float64/int64; no missing; 1,081 duplicate rows
- Class 0=284,315, Class1=492 (0.1727% fraud)
See `reports/results/data_inspection.json`, `docs/REPRODUCIBILITY.md`.

## 4. EDA
Plots in `reports/figures/01-07*`; summary `reports/results/eda_summary.json`; notebook `notebooks/01_data_inspection_eda.ipynb`. Observations: severe imbalance; right-skewed Amount; log1p helpful; some V-features show class separation (association not causation); V PCA features mostly low pairwise correlation; Time sequential. No causal claims.

## 5. Preprocessing
- Remove exact duplicates before splitting.
- Stratified random 60/20/20 train/val/test `random_state=42`.
- Test set untouched until final evaluation; validation for threshold/model selection.
- `RobustScaler` on `Time`,`Amount`; `V1..V28` passthrough; `ColumnTransformer` inside `Pipeline`.
- No real card data; no secrets.

## 6. Leakage Prevention
- All learned preprocessing/feature selection fit on training only.
- Sklearn `Pipeline` + CV refits preprocessing within folds.
- SMOTE (controlled experiment) only inside imblearn `Pipeline` training; never val/test.
- No test usage for tuning/threshold/model decisions.
- Time-aware split considered; stratified chosen; temporal drift limitation documented.

## 7. Feature Selection (>=3, training-only)
1. Filter: `SelectKBest(mutual_info_classif, k=20)`
2. Wrapper: `RFECV(LogisticRegression liblinear balanced, cv=3, scoring=average_precision)`
3. Embedded: `L1 LogisticRegression(saga,C=0.1,balanced)` + median threshold
Baseline all-30 compared on validation. Actual: `backend/artifacts/feature_selection.json`, `reports/results/feature_selection_comparison.csv`. All-features retained. Feature engineering log1p Amount considered; retained only if supported — documented.

## 8. Algorithms
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. SVM — `LinearSVC` for computational feasibility on 284k rows; `decision_function` for ranking metrics
5. XGBoost Classifier
Suitable per-estimator preprocessing; not forcing identical preprocessing.

## 9. Tuning
`RandomizedSearchCV(n_iter=5, cv=3 StratifiedKFold, scoring='average_precision', random_state=42)`, training-only. >=3 meaningful hyperparameters per model. Scoring=PR-AUC for imbalance. Baseline CV + tuned CV. Details `backend/artifacts/evaluation_metrics.json`, `notebooks/03`. Choice: average precision aligned with fraud detection; not test-tuned.

## 10. Imbalance
class_weight balanced / scale_pos_weight tested; SMOTE controlled inside training pipeline. Observed class_weight better PR-AUC in run; no assumption SMOTE better. Not resampling val/test.

## 11. Evaluation
Untouched test metrics (actual `reports/results/test_results.csv`):
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9059 | 0.8105 | 0.8556 | 0.9571 | 0.8256 | 0.9995 |
| Random Forest | 0.9306 | 0.7053 | 0.8024 | 0.9339 | 0.8015 | 0.9994 |
| Decision Tree | 0.5068 | 0.7895 | 0.6173 | 0.8939 | 0.7200 | 0.9984 |
| SVM (LinearSVC) | 0.8690 | 0.7684 | 0.8156 | 0.9598 | 0.7117 | 0.9994 |
| Logistic Regression | 0.8043 | 0.7789 | 0.7914 | 0.9616 | 0.6990 | 0.9993 |
Confusion matrices `reports/figures/cm_*.png`. Baseline vs optimized `reports/figures/09`. Baseline vs tuned `reports/results/phase1_summary.md`. No fabricated scores.

## 12. Threshold Analysis
Validation-only best-F1 threshold 0.4199507 (val P=0.9186 R=0.8404 F1=0.8778); default selected_threshold=0.5 saved. Never test-tuned.

## 13. False Positives / False Negatives
FPs create false alarms/friction; FNs miss fraud (costly). Recall/PR-AUC emphasized. Confusion matrices inspected. Domain threshold tradeoff for future work.

## 14. Overfitting
CV + untouched test; Random Forest tuned CV 0.8179 vs baseline 0.8304 (not guaranteed improvement); XGBoost stable; honest reporting.

## 15. Model Selection
Selected by validation PR-AUC = **Random Forest**; saved full pipeline. XGBoost had slightly higher test PR-AUC (0.8256 vs 0.8015) reported honestly; selection used validation only. Not reliable for real banking.

## 16. Persistence
`backend/artifacts/model_pipeline.joblib` full preprocessing+model; metadata feature order/target/threshold/version/date; metrics; `ml.evaluation.verify_artifact` reload test (identical predictions). Joblib artifact gitignored; regenerate via documented command.

## 17. Backend
FastAPI/Pydantic/Uvicorn; model loaded once; no retraining; validated inputs; no real card numbers; CORS; structured logs; `/api/health|model-info|predict|predict/batch|metrics|feature-importance`; OpenAPI. See `docs/API.md`, `backend/README.md`.

## 18. Frontend
React+Vite+TS; React Router; Recharts; responsive; sidebar; Dashboard/FraudDetection/ModelComparison/About; reusable components; typed API; validation; loading/error/empty; `VITE_API_BASE_URL`; no secrets in browser; no model artifacts in browser. See `frontend/README.md`.

## 19. Testing
Backend 21 tests (pytest) + integration; frontend 5 tests (Vitest/Testing Library); lint/type/build; Phase 4 E2E results `docs/PHASE4_RESULTS.md`. Actual commands documented.

## 20. Reproducibility
`docs/REPRODUCIBILITY.md`; seeds=42; pinned requirements; commands; versions.

## 21. Limitations & Future Work
Single split/seed; temporal drift not evaluated; LinearSVC not probability-calibrated; accuracy misleading; academic prototype. Future: time-aware backtesting, calibration, threshold cost optimization, more error analysis, screenshots, deployment.

## 22. Conclusion
Five models trained/tuned; 3 feature selection; leakage-safe; untouched test; saved pipeline; FastAPI; React; integration verified. Not production-ready.
