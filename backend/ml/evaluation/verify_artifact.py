"""Verify saved model artifact loads and predicts consistently."""

from __future__ import annotations

import json

import joblib

from ml.config import METADATA_ARTIFACT, MODEL_ARTIFACT, RESULTS_DIR
from ml.data.load_data import load_raw_data
from ml.data.split import split_data


def main() -> dict:
    if not MODEL_ARTIFACT.exists():
        raise FileNotFoundError(f"Model artifact missing: {MODEL_ARTIFACT}")
    model = joblib.load(MODEL_ARTIFACT)
    meta = json.loads(METADATA_ARTIFACT.read_text(encoding="utf-8")) if METADATA_ARTIFACT.exists() else {}

    df = load_raw_data()
    splits = split_data(df)
    X_test, y_test = splits["X_test"], splits["y_test"]
    sample = X_test.iloc[:10]
    pred = model.predict(sample)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(sample)[:, 1]
    else:
        s = model.decision_function(sample)
        proba = (s - s.min()) / (s.max() - s.min() + 1e-12)

    # reload again
    model2 = joblib.load(MODEL_ARTIFACT)
    pred2 = model2.predict(sample)
    result = {
        "artifact": str(MODEL_ARTIFACT),
        "model_name": meta.get("model_name"),
        "same_predictions_after_reload": pred.tolist() == pred2.tolist(),
        "sample_predictions": pred.tolist(),
        "sample_scores": [float(x) for x in proba],
        "sample_actual": y_test.iloc[:10].tolist(),
    }
    out = RESULTS_DIR / "artifact_verification.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
