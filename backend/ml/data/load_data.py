"""Dataset loading and basic validation."""

from __future__ import annotations

import pandas as pd

from ml.config import DATA_PATH, EXPECTED_COLUMNS, TARGET_COL


def load_raw_data(path=DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place creditcard.csv in data/ (see data/README.md)."
        )
    df = pd.read_csv(path)
    return df


def validate_schema(df: pd.DataFrame) -> dict:
    issues = []
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")
    if extra_cols:
        issues.append(f"Unexpected columns: {extra_cols}")
    if TARGET_COL in df.columns:
        bad_labels = sorted(set(df[TARGET_COL].dropna().unique()) - {0, 1})
        if bad_labels:
            issues.append(f"Unexpected target labels: {bad_labels}")
    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
    }
