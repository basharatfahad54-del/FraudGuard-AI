"""Model loading and inference service.

The saved artifact contains the full preprocessing + classifier pipeline.
It is loaded once at application startup and reused for every request.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger("fraudguard.model")


class ModelService:
    def __init__(self, artifact_path: str | Path, metadata_path: str | Path, metrics_path: str | Path):
        self.artifact_path = Path(artifact_path)
        self.metadata_path = Path(metadata_path)
        self.metrics_path = Path(metrics_path)
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        if self.loaded and self.pipeline is not None:
            return
        try:
            if not self.artifact_path.exists():
                raise FileNotFoundError(f"Model artifact not found: {self.artifact_path}")
            if not self.metadata_path.exists():
                raise FileNotFoundError(f"Model metadata not found: {self.metadata_path}")

            self.pipeline = joblib.load(self.artifact_path)
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.metrics = (
                json.loads(self.metrics_path.read_text(encoding="utf-8"))
                if self.metrics_path.exists()
                else {}
            )

            feature_names = self.metadata.get("feature_names")
            if not feature_names or len(feature_names) != 30:
                raise ValueError("Metadata feature_names is missing or does not contain 30 features")
            if not hasattr(self.pipeline, "predict"):
                raise ValueError("Loaded artifact does not expose a predict method")

            self.loaded = True
            self.load_error = None
            logger.info("model_loaded", extra={"event": "model_loaded", "path": str(self.artifact_path)})
        except Exception as exc:  # noqa: BLE001 - we want clear startup diagnostics
            self.loaded = False
            self.load_error = f"{type(exc).__name__}: {exc}"
            logger.error("model_load_failed: %s", self.load_error, extra={"event": "model_load_failed"})

    @property
    def feature_names(self) -> list[str]:
        return list(self.metadata.get("feature_names", []))

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "unknown"))

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("selected_threshold", 0.5))

    def predict(self, features: dict[str, float]) -> tuple[int, float | None]:
        if not self.loaded or self.pipeline is None:
            raise RuntimeError(self.load_error or "Model is not loaded")
        missing = [f for f in self.feature_names if f not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        # Keep exact feature order expected by the fitted pipeline.
        row = pd.DataFrame([[float(features[f]) for f in self.feature_names]], columns=self.feature_names)
        if hasattr(self.pipeline, "predict_proba"):
            probability = float(self.pipeline.predict_proba(row)[0, 1])
            predicted = int(probability >= self.threshold)
            return predicted, probability
        if hasattr(self.pipeline, "decision_function"):
            score = float(self.pipeline.decision_function(row)[0])
            predicted = int(score >= 0)
            return predicted, None
        predicted = int(self.pipeline.predict(row)[0])
        return predicted, None

    def feature_importance(self) -> dict[str, Any]:
        if not self.loaded or self.pipeline is None:
            return {"available": False, "method": "none", "features": [], "note": "Model not loaded"}
        try:
            clf = self.pipeline.named_steps.get("clf") if hasattr(self.pipeline, "named_steps") else None
            pre = self.pipeline.named_steps.get("pre") if hasattr(self.pipeline, "named_steps") else None
            if clf is None or not hasattr(clf, "feature_importances_"):
                return {
                    "available": False,
                    "method": "none",
                    "features": [],
                    "note": f"{self.model_name} does not expose feature_importances_",
                }
            importances = np.asarray(clf.feature_importances_, dtype=float)
            if pre is not None and hasattr(pre, "get_feature_names_out"):
                names = list(pre.get_feature_names_out())
            else:
                names = self.feature_names
            pairs = sorted(zip(names, importances), key=lambda x: x[1], reverse=True)
            return {
                "available": True,
                "method": "model.feature_importances_",
                "features": [{"feature": str(n), "importance": float(v)} for n, v in pairs],
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("feature_importance_unavailable: %s", exc)
            return {
                "available": False,
                "method": "none",
                "features": [],
                "note": f"Feature importance unavailable: {exc}",
            }
