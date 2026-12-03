"""Central configuration for FraudGuard AI ML pipeline."""

from __future__ import annotations

from pathlib import Path

# Paths
BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
DATA_PATH = ROOT_DIR / "data" / "creditcard.csv"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# Reproducibility
RANDOM_STATE = 42

# Data
TARGET_COL = "Class"
FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_COLUMNS = FEATURE_COLS + [TARGET_COL]

# Split
TEST_SIZE = 0.2
VAL_SIZE = 0.2  # of temp (train+val) => 20% overall when test is 20%
# Final split: 60% train, 20% val, 20% test

# CV / tuning
CV_FOLDS = 5
SCORING = "average_precision"  # PR-AUC; aligned with imbalanced fraud detection
N_JOBS = -1

# Artifacts
MODEL_ARTIFACT = ARTIFACTS_DIR / "model_pipeline.joblib"
METADATA_ARTIFACT = ARTIFACTS_DIR / "model_metadata.json"
METRICS_ARTIFACT = ARTIFACTS_DIR / "evaluation_metrics.json"
FEATURES_ARTIFACT = ARTIFACTS_DIR / "feature_selection.json"


def ensure_dirs() -> None:
    for p in [ARTIFACTS_DIR, FIGURES_DIR, RESULTS_DIR, NOTEBOOKS_DIR]:
        p.mkdir(parents=True, exist_ok=True)
