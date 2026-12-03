r"""Phase 1: feature selection, training, tuning, evaluation, artifact saving.

Run from backend/: .\.venv\Scripts\python.exe -m ml.training.run_phase1
"""

from __future__ import annotations

import json
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFECV, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from ml.config import (
    CV_FOLDS,
    FEATURES_ARTIFACT,
    FIGURES_DIR,
    METADATA_ARTIFACT,
    METRICS_ARTIFACT,
    MODEL_ARTIFACT,
    RANDOM_STATE,
    RESULTS_DIR,
    SCORING,
    TARGET_COL,
    ensure_dirs,
)
from ml.data.load_data import load_raw_data
from ml.data.split import split_data

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    # V1-V28 are PCA components already; Time and Amount benefit from robust scaling.
    scale_cols = [c for c in ["Time", "Amount"] if c in feature_names]
    passthrough_cols = [c for c in feature_names if c not in scale_cols]
    transformers = []
    if scale_cols:
        transformers.append(("scale", RobustScaler(), scale_cols))
    if passthrough_cols:
        transformers.append(("pass", "passthrough", passthrough_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop", verbose_feature_names_out=False)


def get_models(scale_pos_weight: float) -> dict:
    # scale_pos_weight = neg/pos for XGBoost
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, solver="lbfgs"
        ),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "SVM (LinearSVC)": LinearSVC(
            class_weight="balanced", random_state=RANDOM_STATE, dual="auto", max_iter=5000
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
            tree_method="hist",
        ),
    }


def get_param_distributions() -> dict:
    return {
        "Logistic Regression": {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__class_weight": ["balanced", {0: 1, 1: 10}, {0: 1, 1: 50}],
        },
        "Decision Tree": {
            "clf__max_depth": [4, 8, 12, None],
            "clf__min_samples_split": [2, 10, 50],
            "clf__min_samples_leaf": [1, 5, 20],
            "clf__class_weight": ["balanced", {0: 1, 1: 10}],
        },
        "Random Forest": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [8, 16],
            "clf__min_samples_split": [2, 10],
            "clf__min_samples_leaf": [1, 4],
            "clf__class_weight": ["balanced", "balanced_subsample"],
        },
        "SVM (LinearSVC)": {
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__class_weight": ["balanced", {0: 1, 1: 10}],
            "clf__loss": ["squared_hinge"],
            "clf__max_iter": [3000, 5000],
        },
        "XGBoost": {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [3, 4, 6],
            "clf__learning_rate": [0.03, 0.1, 0.2],
            "clf__subsample": [0.8, 1.0],
            "clf__colsample_bytree": [0.8, 1.0],
        },
    }


def score_model(model, X, y) -> dict:
    # LinearSVC has decision_function, not predict_proba
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # min-max to [0,1] for reporting; ROC-AUC/PR-AUC are rank-based anyway
        smin, smax = scores.min(), scores.max()
        proba = (scores - smin) / (smax - smin + 1e-12)
    else:
        proba = model.predict(X).astype(float)
    pred = model.predict(X)
    return {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


def feature_selection_experiments(X_train, y_train, feature_names: list[str]) -> dict:
    """Three feature-selection techniques fitted on training data only."""
    ensure_dirs()
    pre = build_preprocessor(feature_names)
    X_train_pre = pre.fit_transform(X_train)
    # get feature names after transform
    try:
        out_names = list(pre.get_feature_names_out())
    except Exception:
        out_names = feature_names

    results = {}

    # 1. Filter: mutual information
    k = min(20, len(out_names))
    mi = SelectKBest(mutual_info_classif, k=k)
    mi.fit(X_train_pre, y_train)
    mi_scores = pd.Series(mi.scores_, index=out_names).sort_values(ascending=False)
    mi_selected = [out_names[i] for i in mi.get_support(indices=True)]
    results["filter_mutual_information"] = {
        "method": "SelectKBest with mutual_info_classif",
        "k": k,
        "selected_features": mi_selected,
        "scores_top20": {k: float(v) for k, v in mi_scores.head(20).items()},
    }

    # 2. Wrapper: RFECV with Logistic Regression
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, solver="liblinear")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rfecv = RFECV(estimator=lr, step=2, cv=cv, scoring=SCORING, min_features_to_select=10, n_jobs=-1)
    rfecv.fit(X_train_pre, y_train)
    rfe_selected = [n for n, s in zip(out_names, rfecv.support_) if s]
    results["wrapper_rfecv_logistic_regression"] = {
        "method": "RFECV with LogisticRegression (liblinear, balanced)",
        "cv_folds": 3,
        "scoring": SCORING,
        "n_selected": int(rfecv.n_features_),
        "selected_features": rfe_selected,
    }

    # 3. Embedded: L1-regularized Logistic Regression
    l1 = LogisticRegression(
        penalty="l1", solver="saga", C=0.1, class_weight="balanced",
        random_state=RANDOM_STATE, max_iter=3000
    )
    l1.fit(X_train_pre, y_train)
    sel_l1_mask = np.abs(l1.coef_[0]) >= np.median(np.abs(l1.coef_[0]))
    l1_selected = [n for n, s in zip(out_names, sel_l1_mask) if s]
    l1_coefs = pd.Series(np.abs(l1.coef_[0]), index=out_names).sort_values(ascending=False)
    results["embedded_l1_logistic_regression"] = {
        "method": "L1-regularized LogisticRegression (saga, C=0.1, balanced) + SelectFromModel(median)",
        "n_selected": len(l1_selected),
        "selected_features": l1_selected,
        "top_abs_coefficients": {k: float(v) for k, v in l1_coefs.head(20).items()},
    }

    # Baseline: all features
    results["baseline_all_features"] = {
        "method": "All eligible features (no selection)",
        "n_selected": len(out_names),
        "selected_features": out_names,
    }

    out = FEATURES_ARTIFACT
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved feature selection results: {out}")
    for k, v in results.items():
        print(f" - {k}: {len(v['selected_features'])} features")
    return results


def evaluate_feature_selections(X_train, y_train, X_val, y_val, feature_names, fs_results):
    """Compare feature-selection methods against all-features baseline using LogReg."""
    pre = build_preprocessor(feature_names)
    Xtr = pre.fit_transform(X_train)
    Xva = pre.transform(X_val)
    try:
        out_names = list(pre.get_feature_names_out())
    except Exception:
        out_names = feature_names
    name_to_idx = {n: i for i, n in enumerate(out_names)}

    rows = []
    for key, info in fs_results.items():
        sel = info["selected_features"]
        idx = [name_to_idx[n] for n in sel if n in name_to_idx]
        if not idx:
            continue
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, solver="liblinear")
        clf.fit(Xtr[:, idx], y_train)
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(Xva[:, idx])[:, 1]
        else:
            s = clf.decision_function(Xva[:, idx])
            proba = (s - s.min()) / (s.max() - s.min() + 1e-12)
        pred = clf.predict(Xva[:, idx])
        rows.append({
            "selection_method": key,
            "n_features": len(idx),
            "val_precision": float(precision_score(y_val, pred, zero_division=0)),
            "val_recall": float(recall_score(y_val, pred, zero_division=0)),
            "val_f1": float(f1_score(y_val, pred, zero_division=0)),
            "val_roc_auc": float(roc_auc_score(y_val, proba)),
            "val_pr_auc": float(average_precision_score(y_val, proba)),
        })
    df = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    out = RESULTS_DIR / "feature_selection_comparison.csv"
    df.to_csv(out, index=False)
    print("\nFeature selection comparison (validation):")
    print(df.to_string(index=False))
    return df


def cv_baseline(name, model, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }
    start = time.time()
    cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1, error_score="raise")
    elapsed = time.time() - start
    return {
        "model": name,
        "cv_precision_mean": float(np.mean(cv_res["test_precision"])),
        "cv_recall_mean": float(np.mean(cv_res["test_recall"])),
        "cv_f1_mean": float(np.mean(cv_res["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(cv_res["test_roc_auc"])),
        "cv_pr_auc_mean": float(np.mean(cv_res["test_pr_auc"])),
        "cv_pr_auc_std": float(np.std(cv_res["test_pr_auc"])),
        "cv_time_seconds": float(elapsed),
    }


def plot_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Legit (0)", "Fraud (1)"], yticklabels=["Legit (0)", "Fraud (1)"])
    ax.set_title(title)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def find_best_threshold(y_true, proba):
    # Optimize F1 on validation; do not use test.
    precisions, recalls, thresholds = precision_recall_curve(y_true, proba)
    f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return {
        "threshold": float(thresholds[best_idx]),
        "val_precision": float(precisions[best_idx]),
        "val_recall": float(recalls[best_idx]),
        "val_f1": float(f1s[best_idx]),
    }


def main():
    ensure_dirs()
    df = load_raw_data()
    splits = split_data(df)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    feature_names = list(X_train.columns)

    # Feature selection (training only) - cache if available
    if FEATURES_ARTIFACT.exists():
        fs_results = json.loads(FEATURES_ARTIFACT.read_text(encoding="utf-8"))
        print(f"Loaded cached feature selection: {FEATURES_ARTIFACT}")
    else:
        fs_results = feature_selection_experiments(X_train, y_train, feature_names)
    fs_compare_path = RESULTS_DIR / "feature_selection_comparison.csv"
    if fs_compare_path.exists():
        fs_compare = pd.read_csv(fs_compare_path)
        print(f"Loaded cached feature selection comparison: {fs_compare_path}")
    else:
        fs_compare = evaluate_feature_selections(X_train, y_train, X_val, y_val, feature_names, fs_results)

    # Controlled imbalance experiment: SMOTE inside imblearn pipeline (training folds only)
    smote_exp = {}
    pre = build_preprocessor(feature_names)
    smote_pipe = ImbPipeline([
        ("pre", clone(pre)),
        ("smote", SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.1)),
        ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, solver="liblinear")),
    ])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    smote_cv = cross_validate(smote_pipe, X_train, y_train, cv=cv,
                              scoring={"pr_auc": "average_precision", "recall": "recall", "f1": "f1"},
                              n_jobs=-1)
    smote_pipe.fit(X_train, y_train)
    smote_val = score_model(smote_pipe, X_val, y_val)
    smote_exp = {
        "description": "LogisticRegression with SMOTE(sampling_strategy=0.1) inside imblearn Pipeline; resampling occurs only within training folds/data.",
        "cv_pr_auc_mean": float(np.mean(smote_cv["test_pr_auc"])),
        "cv_recall_mean": float(np.mean(smote_cv["test_recall"])),
        "cv_f1_mean": float(np.mean(smote_cv["test_f1"])),
        "val_metrics": smote_val,
    }
    # class weight baseline for comparison
    cw_pipe = Pipeline([("pre", clone(pre)), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE, solver="liblinear"))])
    cw_cv = cross_validate(cw_pipe, X_train, y_train, cv=cv,
                           scoring={"pr_auc": "average_precision", "recall": "recall", "f1": "f1"}, n_jobs=-1)
    cw_pipe.fit(X_train, y_train)
    cw_val = score_model(cw_pipe, X_val, y_val)
    smote_exp["class_weight_comparison"] = {
        "description": "LogisticRegression with class_weight='balanced' (no resampling).",
        "cv_pr_auc_mean": float(np.mean(cw_cv["test_pr_auc"])),
        "cv_recall_mean": float(np.mean(cw_cv["test_recall"])),
        "cv_f1_mean": float(np.mean(cw_cv["test_f1"])),
        "val_metrics": cw_val,
    }

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    models = get_models(scale_pos_weight)
    param_dists = get_param_distributions()

    baseline_rows = []
    tuned_rows = []
    best_estimators = {}
    tuning_details = {}

    for name, model in models.items():
        print(f"\n=== {name} ===")
        pipe = Pipeline([("pre", build_preprocessor(feature_names)), ("clf", model)])

        # Baseline CV
        base = cv_baseline(name, pipe, X_train, y_train)
        baseline_rows.append(base)
        print(f"Baseline CV PR-AUC: {base['cv_pr_auc_mean']:.4f} ({base['cv_time_seconds']:.1f}s)")

        # Tuning (train only, CV)
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_dists[name],
            n_iter=5,
            scoring=SCORING,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        tune_time = time.time() - t0
        best_estimators[name] = search.best_estimator_
        tuning_details[name] = {
            "search_type": "RandomizedSearchCV",
            "n_iter": 8,
            "cv_folds": 3,
            "scoring": SCORING,
            "param_distributions": {k: [str(x) for x in v] for k, v in param_dists[name].items()},
            "best_params": {k: str(v) for k, v in search.best_params_.items()},
            "best_cv_pr_auc": float(search.best_score_),
            "tuning_time_seconds": float(tune_time),
        }
        tuned_rows.append({
            "model": name,
            "best_cv_pr_auc": float(search.best_score_),
            "tuning_time_seconds": float(tune_time),
            **{k: str(v) for k, v in search.best_params_.items()},
        })
        print(f"Tuned CV PR-AUC: {search.best_score_:.4f} ({tune_time:.1f}s)")

    baseline_df = pd.DataFrame(baseline_rows)
    tuned_df = pd.DataFrame(tuned_rows)
    baseline_df.to_csv(RESULTS_DIR / "baseline_cv_results.csv", index=False)
    tuned_df.to_csv(RESULTS_DIR / "tuned_cv_results.csv", index=False)

    # Select best model by validation PR-AUC (not test)
    val_scores = []
    for name, est in best_estimators.items():
        m = score_model(est, X_val, y_val)
        val_scores.append({"model": name, **m})
    val_df = pd.DataFrame(val_scores).sort_values("pr_auc", ascending=False)
    val_df.to_csv(RESULTS_DIR / "validation_results.csv", index=False)
    best_name = val_df.iloc[0]["model"]
    best_model = best_estimators[best_name]
    print(f"\nBest model by validation PR-AUC: {best_name}")

    # Threshold analysis on validation only
    if hasattr(best_model, "predict_proba"):
        val_proba = best_model.predict_proba(X_val)[:, 1]
    else:
        s = best_model.decision_function(X_val)
        val_proba = (s - s.min()) / (s.max() - s.min() + 1e-12)
    threshold_info = find_best_threshold(y_val.values, val_proba)

    # Final untouched test evaluation
    test_rows = []
    for name, est in best_estimators.items():
        m = score_model(est, X_test, y_test)
        test_rows.append({"model": name, **m})
        cm = np.array(m["confusion_matrix"])
        plot_confusion_matrix(cm, f"Confusion Matrix - {name}", FIGURES_DIR / f"cm_{name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png")
    test_df = pd.DataFrame(test_rows).sort_values("pr_auc", ascending=False)
    # Save without confusion matrix in CSV
    test_csv = test_df.drop(columns=["confusion_matrix"])
    test_csv.to_csv(RESULTS_DIR / "test_results.csv", index=False)

    # Comparison plot
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    x = np.arange(len(test_csv))
    width = 0.15
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, test_csv[metric], width, label=metric)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(test_csv["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Test Metrics by Model (Untouched Test Set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_model_test_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Baseline vs tuned (CV PR-AUC)
    fig, ax = plt.subplots(figsize=(9, 4))
    names = baseline_df["model"]
    ax.bar(np.arange(len(names)) - 0.2, baseline_df["cv_pr_auc_mean"], 0.4, label="Baseline CV PR-AUC")
    tuned_map = {r["model"]: r["best_cv_pr_auc"] for _, r in tuned_df.iterrows()}
    ax.bar(np.arange(len(names)) + 0.2, [tuned_map[n] for n in names], 0.4, label="Tuned CV PR-AUC")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Baseline vs Tuned (Cross-Validation PR-AUC)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_baseline_vs_tuned.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Save final pipeline (preprocessor + model) - best estimator already is Pipeline(pre, clf)
    joblib.dump(best_model, MODEL_ARTIFACT)
    metadata = {
        "model_name": best_name,
        "model_version": "1.0.0",
        "trained_at": pd.Timestamp.utcnow().isoformat(),
        "random_state": RANDOM_STATE,
        "target_col": TARGET_COL,
        "target_mapping": {"0": "legitimate", "1": "fraudulent"},
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "split_strategy": splits["split_info"],
        "scoring": SCORING,
        "threshold_analysis_validation_only": threshold_info,
        "selected_threshold": 0.5,
        "notes": [
            "Threshold analysis performed on validation set only; test set untouched.",
            "SVM implemented as LinearSVC for computational feasibility on 284k rows; decision_function used for score-based metrics.",
            "No real cardholder data used."
        ],
    }
    METADATA_ARTIFACT.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metrics_payload = {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "dataset": {"rows": int(df.shape[0]), "cols": int(df.shape[1]), **{k: int(v) for k, v in df[TARGET_COL].value_counts().to_dict().items()}},
        "split": splits["split_info"],
        "feature_selection": fs_results,
        "feature_selection_comparison_validation": fs_compare.to_dict(orient="records"),
        "imbalance_experiment": smote_exp,
        "baseline_cv": baseline_rows,
        "tuning": tuning_details,
        "validation": val_scores,
        "test": test_rows,
        "best_model": best_name,
        "threshold_analysis_validation_only": threshold_info,
    }
    METRICS_ARTIFACT.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Verification: reload and compare
    loaded = joblib.load(MODEL_ARTIFACT)
    sample = X_test.iloc[:5]
    orig_pred = best_model.predict(sample).tolist()
    load_pred = loaded.predict(sample).tolist()
    orig_proba = (best_model.predict_proba(sample)[:, 1].tolist() if hasattr(best_model, "predict_proba")
                  else best_model.decision_function(sample).tolist())
    load_proba = (loaded.predict_proba(sample)[:, 1].tolist() if hasattr(loaded, "predict_proba")
                  else loaded.decision_function(sample).tolist())
    verification = {
        "same_predictions": orig_pred == load_pred,
        "max_proba_diff": float(np.max(np.abs(np.array(orig_proba) - np.array(load_proba)))),
        "orig_pred": orig_pred,
        "load_pred": load_pred,
    }
    (RESULTS_DIR / "artifact_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    print("\nArtifact verification:", verification)
    print(f"Saved model: {MODEL_ARTIFACT}")
    print(f"Saved metrics: {METRICS_ARTIFACT}")
    return verification


if __name__ == "__main__":
    main()



