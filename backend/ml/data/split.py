"""Train/validation/test split with leakage prevention."""

from __future__ import annotations

import json

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import RANDOM_STATE, RESULTS_DIR, TARGET_COL, TEST_SIZE, VAL_SIZE, ensure_dirs


def split_data(df: pd.DataFrame) -> dict:
    """Stratified 60/20/20 split.

    Rationale: preserves class ratio in all splits for stable evaluation on this highly
    imbalanced dataset. The dataset includes `Time` (seconds elapsed), so a time-aware
    split is an alternative; we document that as a limitation because class distribution
    over time can vary and temporal drift is not fully evaluated here.
    """
    ensure_dirs()
    df = df.copy()
    # Remove exact duplicates before splitting to avoid identical rows leaking across splits.
    dup_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    # First split: train+val vs test (test untouched until final evaluation)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    # Second split: train vs val (val is 20% overall = 0.25 of temp)
    val_fraction_of_temp = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_fraction_of_temp, random_state=RANDOM_STATE, stratify=y_temp
    )

    split_info = {
        "strategy": "stratified_random",
        "random_state": RANDOM_STATE,
        "duplicates_removed_before_split": dup_count,
        "rationale": (
            "Stratified random split preserves rare fraud class in train/val/test. "
            "Time-aware split was considered because Time is sequential; stratified split chosen "
            "for stable class representation. Limitation: temporal drift is not evaluated."
        ),
        "sizes": {
            "total_after_dedup": int(len(df)),
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "class_counts": {
            "train": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "val": {str(k): int(v) for k, v in y_val.value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        },
    }
    out = RESULTS_DIR / "split_info.json"
    out.write_text(json.dumps(split_info, indent=2), encoding="utf-8")
    print(json.dumps(split_info, indent=2))
    return {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "split_info": split_info,
    }
