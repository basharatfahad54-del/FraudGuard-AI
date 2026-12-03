# Phase 1 Summary — ML Model Build and Validation

Generated from actual run artifacts in `reports/results/` and `backend/artifacts/`.

## Dataset (verified)
- Source file: `data/creditcard.csv`
- Shape: 284,807 rows × 31 columns
- Columns: `Time, V1..V28, Amount, Class`
- Missing values: 0
- Duplicate rows: 1,081 (removed before splitting)
- Class counts: 0=284,315, 1=492 (fraud 0.1727%)

## Split strategy (leakage prevention)
- Strategy: stratified random split, `random_state=42`
- Rationale: preserves rare fraud class across splits. Time-aware split considered because `Time` is sequential; stratified split chosen for stable class representation. Limitation: temporal drift not evaluated.
- Sizes after dedup (283,726): train 170,235 / val 56,745 / test 56,746
- Class counts train: 0=169,951, 1=284; val: 0=56,651, 1=94; test: 0=56,651, 1=95
- Preprocessing/selection fitted on training data only. Test set untouched until final evaluation.

## Feature selection (3 methods, training-only fit)
| Method | Type | # Selected |
|---|---:|---:|
| SelectKBest(mutual_info_classif, k=20) | Filter | 20 |
| RFECV(LogisticRegression liblinear, balanced, cv=3, scoring=average_precision) | Wrapper | 30 (all kept by RFECV) |
| L1 LogisticRegression(saga, C=0.1, balanced) + median threshold | Embedded | 15 |
| All features baseline | Baseline | 30 |

Validation comparison (LogReg, PR-AUC): baseline/all-features 0.7194, RFECV 0.7194, MI top-20 0.7190, L1-embedded 0.7176. All-features baseline retained for final model training; selection results documented.

## Imbalance handling experiment (controlled, training folds only)
- SMOTE(sampling_strategy=0.1) inside imblearn Pipeline + LogisticRegression: CV PR-AUC 0.7118, CV recall 0.8557, CV F1 0.1298; val PR-AUC 0.6970.
- class_weight='balanced' LogisticRegression (no resampling): CV PR-AUC 0.7391, CV recall 0.9044, CV F1 0.1006; val PR-AUC 0.7194.
- Observation: in this controlled run, class_weight performed better on PR-AUC; SMOTE did not automatically outperform. No resampling applied to val/test.

## Baseline CV (3-fold StratifiedKFold, scoring=average_precision)
| Model | CV Precision | CV Recall | CV F1 | CV ROC-AUC | CV PR-AUC | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0533 | 0.9044 | 0.1006 | 0.9831 | 0.7386 | 5.1 |
| Decision Tree | 0.7455 | 0.6581 | 0.6966 | 0.8289 | 0.4906 | 13.1 |
| Random Forest | 0.9441 | 0.7180 | 0.8149 | 0.9554 | 0.8304 | 274.8 |
| SVM (LinearSVC) | 0.0626 | 0.9044 | 0.1170 | 0.9830 | 0.7134 | 5.3 |
| XGBoost | 0.8366 | 0.8270 | 0.8306 | 0.9850 | 0.8359 | 15.3 |

## Hyperparameter tuning (RandomizedSearchCV, n_iter=5, cv=3, scoring=average_precision, train only)
| Model | Best CV PR-AUC | Tuning time (s) | Key best params |
|---|---:|---:|---|
| Logistic Regression | 0.7381 | 8.7 | C=0.01, solver=liblinear, class_weight={0:1,1:10} |
| Decision Tree | 0.7261 | 46.4 | min_samples_split=2, min_samples_leaf=1, max_depth=8, class_weight={0:1,1:10} |
| Random Forest | 0.8179 | 532.0 | n_estimators=200, min_samples_split=10, min_samples_leaf=1, max_depth=16, class_weight=balanced_subsample |
| SVM (LinearSVC) | 0.7521 | 11.8 | C=1.0, class_weight=balanced, loss=squared_hinge, max_iter=5000 |
| XGBoost | 0.8359 | 22.6 | n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8 |

## Final untouched test evaluation
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.9059 | 0.8105 | 0.8556 | 0.9571 | 0.8256 | 0.9995 |
| Random Forest | 0.9306 | 0.7053 | 0.8024 | 0.9339 | 0.8015 | 0.9994 |
| Decision Tree | 0.5068 | 0.7895 | 0.6173 | 0.8939 | 0.7200 | 0.9984 |
| SVM (LinearSVC) | 0.8690 | 0.7684 | 0.8156 | 0.9598 | 0.7117 | 0.9994 |
| Logistic Regression | 0.8043 | 0.7789 | 0.7914 | 0.9616 | 0.6990 | 0.9993 |

## Model selection
- **Selected by validation PR-AUC:** Random Forest (validation PR-AUC highest among tuned candidates in script run).
- **Test observation:** XGBoost achieved highest test PR-AUC (0.8256) vs Random Forest (0.8015). This is reported honestly; selection used validation only, test remained untouched.
- **Threshold analysis (validation only, Random Forest):** best-F1 threshold 0.4200 (val precision 0.9186, recall 0.8404, F1 0.8778). Default 0.5 retained in metadata; threshold can be configured.
- **Error/overfitting note:** Random Forest tuning CV PR-AUC (0.8179) was below its baseline CV (0.8304), suggesting search space/randomized search did not improve over baseline; XGBoost showed stable CV. False negatives remain costly in fraud detection; threshold/recall tradeoff should be evaluated with domain stakeholders.

## Artifacts
- `backend/artifacts/model_pipeline.joblib` (saved fitted preprocessor+classifier pipeline)
- `backend/artifacts/model_metadata.json`
- `backend/artifacts/evaluation_metrics.json`
- `backend/artifacts/feature_selection.json`
- Verification: reload produced identical predictions on sample (`reports/results/artifact_verification.json`).

## Limitations
- Academic prototype; not for real banking/payment decisions.
- Stratified random split used; temporal drift not evaluated.
- SVM implemented as LinearSVC for computational feasibility on 284k rows.
- Metrics are from one split/random seed; more robust repeated evaluation could be added.
