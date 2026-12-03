# Live-Demo Script

1. **Introduce problem & dataset** — FraudGuard AI; Kaggle Credit Card Fraud; 284,807×31; Class 0/1; ~0.173% fraud; academic prototype.
2. **Show class imbalance & EDA** — `reports/figures/01_class_counts.png`, `02`, `03`, `06`; accuracy misleading.
3. **Show preprocessing & leakage prevention** — dedup; stratified 60/20/20; train-only; RobustScaler; test untouched; `notebooks/02`.
4. **Show three feature-selection methods** — MI filter; RFECV wrapper; L1 embedded; baseline; `notebooks/02`; `reports/results/feature_selection_comparison.csv`.
5. **Show five algorithms & tuning** — LR/DT/RF/SVM(LinearSVC)/XGBoost; RandomizedSearchCV CV train-only; scoring=PR-AUC; `notebooks/03`.
6. **Show actual test metrics & confusion matrix** — `notebooks/04`, `reports/results/test_results.csv`, `reports/figures/cm_*.png`, `reports/figures/08`; FP/FN; honest selection.
7. **Open React app** (`npm run dev`, backend `uvicorn app.main:app --port 8000`) — Dashboard; API online; model loaded.
8. **Submit transaction example** — Load sample (legitimate) or (fraudulent) on Fraud Detection; explain 30 features incl anonymized V1-V28; Predict; explain Legitimate/Potentially fraudulent + probability + disclaimer. Invalid input demo optional.
9. **Model Comparison page** — actual baseline/tuned/test; Not available; accuracy note.
10. **Explain limitations & future** — `docs/TECHNICAL_REPORT.md`; not production; no real card data; `docs/DEPLOYMENT.md`.
