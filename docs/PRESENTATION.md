# FraudGuard AI — Presentation Slides

## 1. Title
FraudGuard AI — Intelligent Credit Card Fraud Detection. Academic prototype. 

## 2. Problem & impact
Fraud loss; need imbalance-aware ML; precision/recall tradeoff.

## 3. Dataset
Kaggle Credit Card Fraud; 284,807×31; `Time,V1..V28,Amount,Class`; no missing; 1,081 dups; 492 fraud ~0.173%; Class 0/1; anonymized PCA; license/approval confirmation.

## 4. EDA
class imbalance; amount skew + log1p; time; feature separation; correlation; association≠causation.

## 5. Leakage-safe ML pipeline
dedup; stratified 60/20/20; train-only preprocessing/selection; Pipeline; SMOTE only in train folds; test untouched.

## 6. Preprocessing & Feature Engineering
RobustScaler Time/Amount; V passthrough; log1p Amount considered; no forced identical preprocessing.

## 7. Three Feature-Selection Methods
Filter MI top20; Wrapper RFECV; Embedded L1; baseline all30; actual comparison; training-only.

## 8. Five Algorithms
LogReg; DecisionTree; RandomForest; SVM(LinearSVC); XGBoost.

## 9. Hyperparameter Tuning
RandomizedSearchCV n_iter5 cv3 scoring=average_precision train-only; >=3 params; baseline vs tuned; no test tuning.

## 10. Evaluation & Results
Untouched test actual table; precision/recall/F1/ROC-AUC/PR-AUC/CM; accuracy supplementary; FP/FN; overfitting; threshold validation-only.

## 11. Final Model
Random Forest selected validation PR-AUC; full Joblib pipeline; metadata; XGBoost test PR-AUC slightly higher honest; not production.

## 12. Architecture
creditcard.csv→inspection→split→prep/selection→5 classifiers→CV→untouched test→saved pipeline→FastAPI→React. `docs/TECHNICAL_REPORT.md`.

## 13. Backend API
endpoints; validated schema; no card data; no retraining; CORS; logs; OpenAPI.

## 14. Frontend
React+Vite+TS; Dashboard; Fraud Detection; Model Comparison; About; responsive; reusable; Recharts; states.

## 15. Testing & Reproducibility
21 backend +5 frontend; integration; lint/type/build; seeds; pinned deps; reproducibility doc; verify_artifact.

## 16. Limitations
academic; not production; imbalance; single split/seed; temporal drift; LinearSVC; not calibrated; no real data; honest no fabricated results.

## 17. Deployment
Phase 7 configs prepared; not deployed without hosting accounts; see `docs/DEPLOYMENT.md`.

## 18. Future Work
time-aware backtesting; calibration; cost-optimal threshold; explainability; screenshots; more tests; deployed URLs.

## 19. Demo
`docs/DEMO_SCRIPT.md`.
