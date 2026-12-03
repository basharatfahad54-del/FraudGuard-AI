"""Phase 1.1: dataset inspection and summary."""

from __future__ import annotations

import json

import pandas as pd

from ml.config import RESULTS_DIR, TARGET_COL, ensure_dirs
from ml.data.load_data import load_raw_data, validate_schema


def inspect_dataset(df: pd.DataFrame) -> dict:
    class_counts = df[TARGET_COL].value_counts().sort_index().to_dict()
    total = len(df)
    class_pct = {str(k): (v / total * 100) for k, v in class_counts.items()}
    summary = {
        "shape": {"rows": int(df.shape[0]), "cols": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items() if int(v) > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "class_percentages": {k: round(v, 6) for k, v in class_pct.items()},
        "amount_stats": df["Amount"].describe().to_dict() if "Amount" in df else {},
        "time_stats": df["Time"].describe().to_dict() if "Time" in df else {},
        "schema_validation": validate_schema(df),
    }
    return summary


def main() -> dict:
    ensure_dirs()
    df = load_raw_data()
    summary = inspect_dataset(df)
    out = RESULTS_DIR / "data_inspection.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(out),
        "rows": summary["shape"]["rows"],
        "cols": summary["shape"]["cols"],
        "missing": summary["missing_values_total"],
        "duplicates": summary["duplicate_rows"],
        "class_counts": summary["class_counts"],
    }, indent=2))
    return summary


if __name__ == "__main__":
    main()
