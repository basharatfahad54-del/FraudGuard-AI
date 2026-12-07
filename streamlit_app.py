"""FraudGuard AI — Streamlit application.

Converts the FraudGuard AI UI + deployment layer to a single-file Streamlit app
ready for Streamlit Community Cloud, while reusing the *untouched* machine
learning pipeline and saved artifacts under ``backend/``.

What this file does NOT do
--------------------------
* It never trains, retrains, refactors or modifies anything in ``backend/ml/``.
* It never alters ``backend/artifacts/model_pipeline.joblib``,
  ``backend/artifacts/model_metadata.json`` or
  ``backend/artifacts/evaluation_metrics.json``.
* It keeps ``backend/ml/`` and ``reports/`` intact and reads directly from the
  existing artifacts + evaluation reports.

Inference reuse
---------------
Inference reuses the project's own helpers where clean:

* ``app.services.model_service.ModelService`` — artifact loading, exact feature
  ordering, ``predict_proba`` and the ``selected_threshold`` decision rule.
* ``app.schemas.transaction.TransactionFeatures`` — Pydantic schema identical to
  the FastAPI backend (30 numeric features, ``Time``/``Amount`` >= 0, finite,
  no extra fields).

Run locally::

    streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud with main file ``streamlit_app.py`` and the
root ``requirements.txt``.
"""

from __future__ import annotations

import html
import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"

MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "model_pipeline.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
EVALUATION_METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
FEATURE_SELECTION_PATH = ARTIFACTS_DIR / "feature_selection.json"

REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

DATA_CSV_PATH = REPO_ROOT / "data" / "creditcard.csv"

# Make ``app`` (backend FastAPI package) importable for helper reuse without
# installing the backend as a package. Requires no modification of backend/.
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# --------------------------------------------------------------------------- #
# Deployment check: ensure inference dependencies are available.
# --------------------------------------------------------------------------- #
# If Streamlit Community Cloud does not install the root ``requirements.txt``
# the app starts with only Streamlit's base environment and cannot unpickle the
# saved pipeline (missing joblib / scikit-learn / scipy). We intentionally do
# NOT pip-install at runtime: downloading/installing scikit-learn + scipy inside
# the running app spikes memory and pushes the free tier over its 1 GB limit.
# Instead we surface a clear message so a Cloud **Reboot** installs packages
# from ``requirements.txt`` in the build environment.
_INFERENCE_MODULES = ("sklearn", "scipy", "joblib")

# PyPI distribution names are intentionally separate from Python import names.
# In particular, `scikit-learn` provides the `sklearn` import; `sklearn` itself
# is not the correct package to install. `scipy` and `joblib` are top-level
# imports and also name their PyPI distributions.
_INFERENCE_PACKAGES = {
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "joblib": "joblib",
}


def _module_is_importable(module_name: str) -> bool:
    """Return whether a top-level module can be found without importing it."""
    import importlib.util

    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        # A broken/partial installation is not a usable inference dependency.
        return False


def missing_inference_modules() -> list[str]:
    """Return required inference *imports* that are not importable.

    Values returned are Python module names (``sklearn``, ``scipy``,
    ``joblib``). Build-time package requirements are listed separately in
    ``_INFERENCE_PACKAGES``; this check never installs anything.
    """
    return [m for m in _INFERENCE_MODULES if not _module_is_importable(m)]


def limit_blas_threads() -> None:
    """Cap BLAS/OpenMP threads to keep memory low on small Cloud instances."""
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:  # noqa: BLE001 - purely an optimization
        pass


# --------------------------------------------------------------------------- #
# Reuse inference / validation helpers from backend/app (clean reuse).
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - import wiring
    from app.services.model_service import ModelService  # type: ignore
except Exception:  # noqa: BLE001 - fall back to a local equivalent
    ModelService = None  # type: ignore[assignment]

try:  # pragma: no cover - import wiring
    from app.schemas.transaction import TransactionFeatures  # type: ignore
except Exception:  # noqa: BLE001
    TransactionFeatures = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- #
# Constants (mirroring backend schemas / FastAPI DISCLAIMER / React copy)
# --------------------------------------------------------------------------- #
APP_TITLE = "FraudGuard AI — Credit Card Fraud Detection"
PAGE_ICON = "🛡️"

# Exact strings used by the backend + React app.
LABEL_LEGITIMATE = "Legitimate"
LABEL_FRAUDULENT = "Potentially fraudulent"
PREDICTION_DISCLAIMER = (
    "Academic prototype prediction; do not use as the sole basis for financial decisions."
)
# React Layout banner.
PROTOTYPE_BANNER = "Academic prototype — not for real banking or payment decisions."
# README academic notice.
ACADEMIC_PROTOTYPE_NOTICE = (
    "**Academic prototype notice:** This project is for educational purposes only. "
    "Predictions are not guaranteed and must not be used as the sole basis for real "
    "banking, payment authorization, or fraud decisions."
)
TARGET_MAPPING_DEFAULT = {"0": "legitimate", "1": "fraudulent"}

# Synthetic/anonymized feature names are matched from model_metadata.json; this
# is only a fallback. Time + V1..V28 + Amount == 30 features.
FALLBACK_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# --------------------------------------------------------------------------- #
# Embedded preset samples (non-sensitive, anonymized; derived from real rows in
# the project's own sample data, mirroring frontend/public/samples and
# backend/tests/fixtures). Used as a fallback; repo files are preferred.
# --------------------------------------------------------------------------- #
_EMBEDDED_LEGIT = {
    "Time": 0.0, "V1": -1.3598071337, "V2": -0.0727811733, "V3": 2.536346738,
    "V4": 1.3781552243, "V5": -0.3383207699, "V6": 0.4623877778, "V7": 0.2395985541,
    "V8": 0.0986979013, "V9": 0.3637869696, "V10": 0.090794172, "V11": -0.5515995333,
    "V12": -0.6178008558, "V13": -0.9913898472, "V14": -0.3111693537, "V15": 1.4681769721,
    "V16": -0.4704005253, "V17": 0.2079712419, "V18": 0.0257905802, "V19": 0.4039929603,
    "V20": 0.2514120982, "V21": -0.0183067779, "V22": 0.2778375756, "V23": -0.1104739102,
    "V24": 0.0669280749, "V25": 0.1285393583, "V26": -0.1891148439, "V27": 0.1335583767,
    "V28": -0.0210530535, "Amount": 149.62,
}
_EMBEDDED_FRAUD = {
    "Time": 406.0, "V1": -2.3122265423, "V2": 1.9519920106, "V3": -1.6098507323,
    "V4": 3.9979055875, "V5": -0.5221878647, "V6": -1.4265453192, "V7": -2.5373873062,
    "V8": 1.3916572483, "V9": -2.7700892772, "V10": -2.7722721447, "V11": 3.2020332071,
    "V12": -2.8999073885, "V13": -0.5952218813, "V14": -4.2892537824, "V15": 0.3897241203,
    "V16": -1.1407471798, "V17": -2.8300556745, "V18": -0.0168224682, "V19": 0.416955705,
    "V20": 0.1269105591, "V21": 0.5172323709, "V22": -0.0350493686, "V23": -0.4652110762,
    "V24": 0.3201981985, "V25": 0.0445191675, "V26": 0.1778397983, "V27": 0.2611450026,
    "V28": -0.1432758747, "Amount": 0.0,
}
SAMPLE_TRANSACTION_PATHS = [
    REPO_ROOT / "frontend" / "public" / "samples" / "sample_transactions.json",
    BACKEND_DIR / "tests" / "fixtures" / "sample_transactions.json",
]

# React app: algorithm list + tech stack (About page), feature schema notes.
ALGORITHMS = [
    "Logistic Regression",
    "Decision Tree Classifier",
    "Random Forest Classifier",
    "Support Vector Machine (implemented as LinearSVC for scale)",
    "XGBoost Classifier",
]

# Risk tiers are a transparent Streamlit-layer convenience derived from
# fraud probability vs the model's selected threshold. The project itself ships
# a *binary* label (Legitimate / Potentially fraudulent); these tiers do not
# change the underlying model output or threshold.
RISK_LOW = "Low"
RISK_MEDIUM = "Medium"
RISK_HIGH = "High"
RISK_UNKNOWN = "Unknown"

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _is_finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _fix_mojibake(text: str) -> str:
    """Best-effort reverse of UTF-8->cp1252 mojibake for display only.

    Never modifies any file on disk; ``reports/`` stays intact. Falls back to
    the original string if the repair is not safe.
    """
    if not text:
        return text
    try:
        repaired = text.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
        return repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None


def _norm_sample_keys(d: dict[str, Any], features: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for f in features:
        v = d.get(f, d.get(f.lower(), 0.0))
        out[f] = float(v) if _is_finite(v) else 0.0
    return out


def _extract_sample(blob: Any, keys: tuple[str, ...], features: list[str]) -> dict[str, float] | None:
    if isinstance(blob, dict):
        for k in keys:
            inner = blob.get(k)
            if isinstance(inner, dict):
                return _norm_sample_keys(inner, features)
        # maybe the dict itself is a feature row
        if any(f in blob for f in features):
            return _norm_sample_keys(blob, features)
    return None


def load_sample_transactions(features: list[str]) -> dict[str, dict[str, float]]:
    """Preset samples.

    Prefer samples already shipped in the repo (React app + backend tests),
    derive from ``data/creditcard.csv`` when available, and fall back to the
    embedded anonymized rows. Output keys: ``legitimate`` / ``fraudulent``.
    """
    legitimate = _norm_sample_keys(_EMBEDDED_LEGIT, features)
    fraudulent = _norm_sample_keys(_EMBEDDED_FRAUD, features)

    # 1) repo-shipped sample JSONs (preferred over embedded)
    for path in SAMPLE_TRANSACTION_PATHS:
        if path.exists():
            try:
                blob = _read_json(path)
            except Exception:  # noqa: BLE001
                continue
            legit = _extract_sample(blob, ("legit", "legitimate", "Legitimate", "0"), features)
            fraud = _extract_sample(blob, ("fraud", "fraudulent", "Fraudulent", "1"), features)
            if legit is not None:
                legitimate = legit
            if fraud is not None:
                fraudulent = fraud

    # 2) derive from raw dataset if available (test data; never required, not committed)
    if DATA_CSV_PATH.exists():
        try:
            raw = pd.read_csv(DATA_CSV_PATH, nrows=200_000)
            if "Class" in raw.columns:
                cols = [c for c in features if c in raw.columns]
                legit_rows = raw[raw["Class"] == 0]
                fraud_rows = raw[raw["Class"] == 1]
                if len(legit_rows) and len(cols):
                    legitimate = _norm_sample_keys(
                        {**_EMBEDDED_LEGIT, **legit_rows.iloc[0][cols].to_dict()}, features
                    )
                if len(fraud_rows) and len(cols):
                    fraudulent = _norm_sample_keys(
                        {**_EMBEDDED_FRAUD, **fraud_rows.iloc[0][cols].to_dict()}, features
                    )
        except Exception:  # noqa: BLE001
            pass

    return {"legitimate": legitimate, "fraudulent": fraudulent}


# --------------------------------------------------------------------------- #
# Cached model loading (@st.cache_resource)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading FraudGuard AI model pipeline…")
def load_pipeline():
    """Load ``backend/artifacts/model_pipeline.joblib`` once (cached)."""
    import joblib

    if not MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_ARTIFACT_PATH}")
    return joblib.load(MODEL_ARTIFACT_PATH)


@st.cache_resource(show_spinner=False)
def load_metadata() -> dict[str, Any]:
    """Load ``backend/artifacts/model_metadata.json`` once (cached)."""
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(f"Model metadata not found: {MODEL_METADATA_PATH}")
    return _read_json(MODEL_METADATA_PATH)


@st.cache_resource(show_spinner=False)
def load_metrics() -> dict[str, Any]:
    """Load ``backend/artifacts/evaluation_metrics.json`` once (cached)."""
    if not EVALUATION_METRICS_PATH.exists():
        return {}
    return _read_json(EVALUATION_METRICS_PATH)


@st.cache_resource(show_spinner=False)
def load_feature_selection() -> dict[str, Any]:
    """Load ``backend/artifacts/feature_selection.json`` once (cached)."""
    if not FEATURE_SELECTION_PATH.exists():
        return {}
    return _read_json(FEATURE_SELECTION_PATH)


def _feature_names(metadata: dict[str, Any]) -> list[str]:
    names = metadata.get("feature_names") or FALLBACK_FEATURES
    return [str(n) for n in names]


def _threshold(metadata: dict[str, Any]) -> float:
    try:
        return float(metadata.get("selected_threshold", 0.5))
    except (TypeError, ValueError):
        return 0.5


def _build_model_service() -> Any:
    """Construct a loaded model service from the cached artifacts.

    Reuses ``backend.app.services.model_service.ModelService`` when available
    (clean reuse); otherwise returns a minimal equivalent shim exposing the same
    interface (``predict`` / ``feature_names`` / ``threshold`` / ``metadata`` /
    ``metrics`` / ``model_name`` / ``model_version``).
    """
    # Retry a failed module-level import. Dependencies are installed at
    # environment build time; never install packages from inside the app.
    global ModelService
    if ModelService is None:
        try:  # pragma: no cover - import wiring
            from app.services.model_service import ModelService as _ModelService

            ModelService = _ModelService
        except Exception:  # noqa: BLE001
            ModelService = None

    pipeline = load_pipeline()
    metadata = load_metadata()
    metrics = load_metrics()

    feature_names = _feature_names(metadata)
    if len(feature_names) != 30:
        raise ValueError(
            f"Metadata feature_names must contain 30 features; got {len(feature_names)}"
        )
    if not hasattr(pipeline, "predict"):
        raise ValueError("Loaded artifact does not expose a predict method")

    if ModelService is not None:
        svc = ModelService(
            artifact_path=str(MODEL_ARTIFACT_PATH),
            metadata_path=str(MODEL_METADATA_PATH),
            metrics_path=str(EVALUATION_METRICS_PATH),
        )
        # Inject cached artifacts; reuse ModelService.predict for inference.
        svc.pipeline = pipeline
        svc.metadata = metadata
        svc.metrics = metrics
        svc.loaded = True
        svc.load_error = None
        return svc

    return _ModelServiceShim(pipeline=pipeline, metadata=metadata, metrics=metrics)


@st.cache_resource(show_spinner="Loading FraudGuard AI model pipeline…")
def get_model_service():
    """@st.cache_resource: model pipeline + metadata + evaluation metrics."""
    return _build_model_service()


class _ModelServiceShim:
    """Fallback equivalent of backend ModelService (used only if import fails)."""

    def __init__(self, pipeline: Any, metadata: dict[str, Any], metrics: dict[str, Any]):
        self.pipeline = pipeline
        self.metadata = metadata
        self.metrics = metrics
        self.loaded = True
        self.load_error: str | None = None

    @property
    def feature_names(self) -> list[str]:
        return _feature_names(self.metadata)

    @property
    def model_name(self) -> str:
        return str(self.metadata.get("model_name", "unknown"))

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def threshold(self) -> float:
        return _threshold(self.metadata)

    def predict(self, features: dict[str, float]) -> tuple[int, float | None]:
        feature_names = self.feature_names
        missing = [f for f in feature_names if f not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        row = pd.DataFrame(
            [[float(features[f]) for f in feature_names]], columns=feature_names
        )
        if hasattr(self.pipeline, "predict_proba"):
            probability = float(self.pipeline.predict_proba(row)[0, 1])
            return int(probability >= self.threshold), probability
        predicted = int(self.pipeline.predict(row)[0])
        return predicted, None


# --------------------------------------------------------------------------- #
# Risk + prediction shaping (matching backend PredictionResponse)
# --------------------------------------------------------------------------- #
def risk_level(probability: float | None, threshold: float, predicted: int) -> str:
    """Transparent 3-tier risk label derived from probability vs threshold."""
    if probability is None or not _is_finite(probability):
        # fall back to the binary model output
        return RISK_HIGH if predicted == 1 else RISK_LOW
    if probability >= threshold:
        return RISK_HIGH
    if probability >= threshold * 0.5:
        return RISK_MEDIUM
    return RISK_LOW


def _label(predicted: int) -> str:
    return LABEL_FRAUDULENT if predicted == 1 else LABEL_LEGITIMATE


def score_feature_frame(service: Any, X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Bulk-score a numeric DataFrame containing exactly the model features.

    Returns a frame aligned to ``X`` with fraud_probability / predicted_class /
    label / risk_level. Rows are expected to be pre-validated numeric.
    """
    threshold = float(getattr(service, "threshold", 0.5))
    pipeline = service.pipeline
    n = len(X)
    proba = np.full(n, np.nan, dtype=float)
    if n:
        X_ordered = X[features].astype(float)
        if hasattr(pipeline, "predict_proba"):
            proba = np.asarray(pipeline.predict_proba(X_ordered))[:, 1].astype(float)
        else:
            preds = np.asarray(pipeline.predict(X_ordered)).astype(int)
            proba = preds.astype(float)
    predicted = (proba >= threshold).astype(int)
    labels = [_label(int(p)) for p in predicted]
    risks = [risk_level(float(p) if _is_finite(p) else None, threshold, int(c))
             for p, c in zip(proba, predicted)]
    return pd.DataFrame(
        {
            "fraud_probability": proba,
            "predicted_class": predicted,
            "label": labels,
            "risk_level": risks,
            "threshold": threshold,
        },
        index=X.index,
    )


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
_BADGE_COLORS = {
    "ok": ("#10B981", "rgba(16, 185, 129, 0.12)"),
    "danger": ("#EF4444", "rgba(239, 68, 68, 0.12)"),
    "warn": ("#F59E0B", "rgba(245, 158, 11, 0.12)"),
    "neutral": ("#94A3B8", "rgba(148, 163, 184, 0.10)"),
    "info": ("#06B6D4", "rgba(6, 182, 212, 0.12)"),
}


def render_badge(text: str, tone: str = "neutral") -> None:
    """Render an escaped, pill-shaped status badge."""
    safe_tone = tone if tone in _BADGE_COLORS else "neutral"
    st.markdown(
        f"<span class='fg-pill fg-pill-{safe_tone}'>{html.escape(str(text))}</span>",
        unsafe_allow_html=True,
    )


def inject_css() -> None:
    """Inject FinTech command-center styling without changing app behavior."""
    st.markdown(
        """
        <style>
        :root {
            --fg-bg: #0B0F19;
            --fg-card: #111827;
            --fg-card-elevated: #172033;
            --fg-border: #1F2937;
            --fg-text: #F9FAFB;
            --fg-muted: #94A3B8;
            --fg-emerald: #10B981;
            --fg-cyan: #06B6D4;
            --fg-amber: #F59E0B;
            --fg-crimson: #EF4444;
        }

        /* Page structure */
        .stApp {
            background:
                radial-gradient(circle at 12% 0%, rgba(6,182,212,.07), transparent 32rem),
                radial-gradient(circle at 88% 8%, rgba(16,185,129,.05), transparent 30rem),
                var(--fg-bg);
            color: var(--fg-text);
        }
        .block-container {
            max-width: 1500px;
            padding-top: 1.2rem !important;
            padding-bottom: 3rem !important;
        }
        [data-testid="stHeader"] {
            background: rgba(11,15,25,.88);
            border-bottom: 1px solid rgba(31,41,55,.65);
            backdrop-filter: blur(12px);
        }
        h1, h2, h3, h4, h5, h6 { letter-spacing: -.025em; color: var(--fg-text); }
        h1 { font-size: clamp(1.7rem, 2.2vw, 2.45rem) !important; }
        p, label, [data-testid="stCaptionContainer"] { line-height: 1.55; }
        .fg-muted { color: var(--fg-muted); font-size: .85rem; }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #0B0F19 100%);
            border-right: 1px solid var(--fg-border);
        }
        [data-testid="stSidebar"] .block-container { padding-top: 1.4rem !important; }
        [data-testid="stSidebar"] [data-testid="stExpander"] {
            border: 1px solid var(--fg-border);
            border-radius: 12px;
            background: rgba(17,24,39,.72);
        }
        .fg-brand {
            display: flex; align-items: center; gap: .75rem;
            padding: .35rem .1rem .85rem; margin-bottom: .65rem;
        }
        .fg-brand-mark {
            width: 2.35rem; height: 2.35rem; border-radius: 11px;
            display: grid; place-items: center;
            background: linear-gradient(135deg, rgba(16,185,129,.22), rgba(6,182,212,.18));
            border: 1px solid rgba(6,182,212,.28); box-shadow: 0 8px 24px rgba(0,0,0,.24);
        }
        .fg-brand-title { font-size: 1.05rem; font-weight: 750; color: var(--fg-text); }
        .fg-brand-subtitle { font-size: .72rem; color: var(--fg-muted); letter-spacing: .04em; }
        .fg-prototype-note {
            border: 1px solid rgba(245,158,11,.25); background: rgba(245,158,11,.07);
            border-radius: 10px; padding: .65rem .75rem; margin: .75rem 0;
            color: #FCD34D; font-size: .78rem; line-height: 1.45;
        }

        /* Cards */
        .fg-card, [data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(17,24,39,.88);
            border: 1px solid var(--fg-border) !important;
            border-radius: 16px !important;
            box-shadow: 0 14px 36px rgba(0,0,0,.16);
        }
        [data-testid="stForm"] { padding: 1rem 1.1rem; }
        .fg-card { padding: 1rem 1.1rem; margin-bottom: 1rem; backdrop-filter: blur(14px); }
        .fg-risk-card {
            background:
                linear-gradient(145deg, rgba(17,24,39,.96), rgba(17,24,39,.78)),
                radial-gradient(circle at 100% 0%, rgba(6,182,212,.10), transparent 12rem);
            border: 1px solid var(--fg-border); border-radius: 18px;
            padding: 1.15rem; box-shadow: 0 18px 44px rgba(0,0,0,.24); backdrop-filter: blur(16px);
        }
        .fg-risk-card-danger { border-color: rgba(239,68,68,.42); box-shadow: 0 18px 44px rgba(239,68,68,.08); }
        .fg-risk-card-ok { border-color: rgba(16,185,129,.38); box-shadow: 0 18px 44px rgba(16,185,129,.07); }
        .fg-result-fraud { border-left: 4px solid var(--fg-crimson); }
        .fg-result-legit { border-left: 4px solid var(--fg-emerald); }
        .fg-section-kicker {
            color: var(--fg-cyan); font-size: .72rem; font-weight: 700;
            letter-spacing: .11em; text-transform: uppercase; margin-bottom: .35rem;
        }

        /* Buttons + pills */
        button, [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button,
        [data-testid="stDownloadButton"] button, [data-testid="stFileUploader"] button {
            border-radius: 10px !important; border: 1px solid var(--fg-border) !important;
            transition: transform .15s ease, border-color .15s ease, box-shadow .15s ease !important;
        }
        [data-testid="stButton"] button { width: 100%; }
        [data-testid="stButton"] button p, [data-testid="stFormSubmitButton"] button p { font-weight: 650; }
        [data-testid="stButton"] button:hover, [data-testid="stFormSubmitButton"] button:hover {
            border-color: rgba(6,182,212,.55) !important; transform: translateY(-1px);
            box-shadow: 0 8px 22px rgba(0,0,0,.22);
        }
        [data-testid="stFormSubmitButton"] button[kind="primary"],
        [data-testid="stButton"] button[kind="primary"],
        [data-testid="stDownloadButton"] button[kind="primary"] {
            background: linear-gradient(135deg, var(--fg-emerald), var(--fg-cyan)) !important;
            color: #04111F !important; border-color: transparent !important; font-weight: 750 !important;
        }
        .fg-pill {
            display: inline-flex; align-items: center; justify-content: center; gap: .35rem;
            border-radius: 999px; padding: .3rem .72rem; font-size: .76rem; font-weight: 700;
            line-height: 1.2; border: 1px solid; white-space: nowrap; margin: .12rem .12rem .12rem 0;
        }
        .fg-pill-ok { color: var(--fg-emerald); border-color: rgba(16,185,129,.38); background: rgba(16,185,129,.12); }
        .fg-pill-danger { color: var(--fg-crimson); border-color: rgba(239,68,68,.40); background: rgba(239,68,68,.12); }
        .fg-pill-warn { color: var(--fg-amber); border-color: rgba(245,158,11,.42); background: rgba(245,158,11,.12); }
        .fg-pill-neutral { color: var(--fg-muted); border-color: rgba(148,163,184,.30); background: rgba(148,163,184,.10); }
        .fg-pill-info { color: var(--fg-cyan); border-color: rgba(6,182,212,.38); background: rgba(6,182,212,.12); }

        /* Metrics + verdict */
        [data-testid="stMetric"] {
            background: rgba(17,24,39,.78); border: 1px solid var(--fg-border);
            border-radius: 14px; padding: .85rem .95rem; min-height: 6.4rem;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p { color: var(--fg-muted) !important; }
        [data-testid="stMetricValue"] { color: var(--fg-text); font-size: 1.45rem; }
        .fg-verdict {
            border-radius: 12px; padding: .9rem 1rem; margin: .35rem 0 .85rem;
            font-weight: 800; font-size: clamp(1.02rem, 1.4vw, 1.25rem); letter-spacing: .015em;
        }
        .fg-verdict-ok { color: var(--fg-emerald); background: rgba(16,185,129,.10); border: 1px solid rgba(16,185,129,.32); }
        .fg-verdict-danger { color: var(--fg-crimson); background: rgba(239,68,68,.10); border: 1px solid rgba(239,68,68,.34); }
        .fg-verdict-neutral { color: var(--fg-muted); background: rgba(148,163,184,.08); border: 1px solid var(--fg-border); }
        .fg-verdict-row { display: flex; flex-wrap: wrap; gap: .35rem; margin: .65rem 0; }

        /* Risk meter */
        .fg-risk-meter-wrap { margin: 1rem 0 .85rem; }
        .fg-risk-meter-labels {
            display: flex; justify-content: space-between; color: var(--fg-muted);
            font-size: .72rem; margin-bottom: .4rem; font-variant-numeric: tabular-nums;
        }
        .fg-risk-meter-value { color: var(--fg-text); font-weight: 800; }
        .fg-risk-meter {
            position: relative; height: 12px; border-radius: 999px; overflow: visible;
            background: rgba(148,163,184,.16); border: 1px solid rgba(148,163,184,.14);
        }
        .fg-risk-meter-fill { height: 100%; border-radius: inherit; transition: width .25s ease; }
        .fg-risk-meter-fill-ok { background: linear-gradient(90deg, rgba(16,185,129,.75), var(--fg-emerald)); }
        .fg-risk-meter-fill-warn { background: linear-gradient(90deg, rgba(245,158,11,.75), var(--fg-amber)); }
        .fg-risk-meter-fill-danger { background: linear-gradient(90deg, rgba(245,158,11,.75), var(--fg-crimson)); }
        .fg-risk-meter-fill-neutral { background: var(--fg-muted); }
        .fg-risk-threshold {
            position: absolute; top: -5px; bottom: -5px; width: 2px; background: var(--fg-cyan);
            box-shadow: 0 0 8px rgba(6,182,212,.55); transform: translateX(-1px);
        }
        .fg-risk-threshold::after {
            content: attr(data-label); position: absolute; left: 50%; bottom: calc(100% + 5px);
            transform: translateX(-50%); color: var(--fg-cyan); font-size: .62rem; white-space: nowrap;
        }

        /* PCA snapshot + drivers */
        .fg-pca-title { color: var(--fg-text); font-weight: 700; font-size: .86rem; margin: .8rem 0 .45rem; }
        .fg-pca-row { display: grid; grid-template-columns: 42px minmax(0,1fr) 62px; align-items: center; gap: .5rem; margin: .32rem 0; }
        .fg-pca-name { color: var(--fg-cyan); font-size: .72rem; font-weight: 750; }
        .fg-pca-value { color: var(--fg-muted); font-size: .72rem; text-align: right; font-variant-numeric: tabular-nums; }
        .fg-pca-bar { height: 6px; border-radius: 999px; background: rgba(148,163,184,.13); overflow: hidden; }
        .fg-pca-bar > span { display: block; height: 100%; border-radius: inherit; background: var(--fg-cyan); }
        .fg-pca-bar > span.negative { background: var(--fg-amber); }
        .fg-driver-row { display: grid; grid-template-columns: 42px minmax(0,1fr); gap: .45rem .55rem; padding: .45rem 0; border-top: 1px solid rgba(31,41,55,.72); }
        .fg-driver-name { color: var(--fg-cyan); font-weight: 750; font-size: .78rem; }
        .fg-driver-meta { color: var(--fg-muted); font-size: .71rem; }
        .fg-driver-bar { grid-column: 2; height: 4px; border-radius: 999px; background: rgba(148,163,184,.12); overflow: hidden; }
        .fg-driver-bar > span { display: block; height: 100%; background: var(--fg-emerald); border-radius: inherit; }

        /* Tabs + expanders */
        [data-testid="stTabs"] [role="tablist"] { gap: .35rem; border-bottom: 1px solid var(--fg-border); }
        [data-testid="stTabs"] button[role="tab"] { border-radius: 9px 9px 0 0; padding: .65rem .9rem; }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--fg-cyan); }
        [data-testid="stExpander"] { border: 1px solid var(--fg-border); border-radius: 13px; background: rgba(17,24,39,.68); }
        [data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--fg-border); border-radius: 12px; overflow: hidden; }
        [data-testid="stImage"] img { border-radius: 12px; border: 1px solid var(--fg-border); }

        /* Compact prototype notice */
        .fg-banner {
            background: rgba(245,158,11,.07); border: 1px solid rgba(245,158,11,.25);
            color: #FCD34D; padding: .55rem .8rem; border-radius: 11px;
            margin-bottom: .95rem; font-size: .8rem; line-height: 1.45;
        }

        /* Inputs */
        input, textarea, [data-baseweb="select"] { border-radius: 9px !important; }
        [data-testid="stNumberInput"] input { font-variant-numeric: tabular-nums; }

        @media (max-width: 900px) {
            .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
            [data-testid="stMetric"] { min-height: 5.5rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner() -> None:
    st.markdown(
        f"<div class='fg-banner'>🛡️ <strong>{html.escape(PROTOTYPE_BANNER)}</strong> "
        "· Academic research only; predictions must not be used for real banking, "
        "payment authorization, or fraud decisions.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Tab 1 — Single Transaction Prediction
# --------------------------------------------------------------------------- #
def _widget_key(name: str) -> str:
    return f"single__{name}"


def _reset_single(values: dict[str, float], features: list[str]) -> None:
    for name in features:
        st.session_state[_widget_key(name)] = float(values.get(name, 0.0))
    st.session_state.pop("single_last_result", None)
    st.session_state.pop("single_last_transaction", None)


def _random_test_case(base: dict[str, float], features: list[str]) -> dict[str, float]:
    """Create a synthetic, finite, valid test case; never reads real card data."""
    rng = np.random.default_rng()
    case = {name: float(base.get(name, 0.0)) for name in features}
    if "Time" in case:
        case["Time"] = float(rng.uniform(0.0, 172_800.0))
    if "Amount" in case:
        case["Amount"] = float(rng.uniform(0.0, 500.0))
    for name in features:
        if name.startswith("V"):
            case[name] = float(rng.standard_normal())
    return case


def _current_feature_values(features: list[str]) -> dict[str, float]:
    values: dict[str, float] = {}
    for name in features:
        value = st.session_state.get(_widget_key(name), 0.0)
        values[name] = float(value) if _is_finite(value) else 0.0
    return values


def _pca_ranked_components(values: dict[str, float], top_n: int = 5) -> list[tuple[str, float]]:
    components: list[tuple[str, float]] = []
    for name, value in values.items():
        if not name.startswith("V") or not _is_finite(value):
            continue
        components.append((name, float(value)))
    components.sort(key=lambda item: abs(item[1]), reverse=True)
    return components[:top_n]


def _render_pca_snapshot(values: dict[str, float], top_n: int = 5) -> None:
    """Render a compact bar preview of the largest active anonymized PCA values."""
    ranked = _pca_ranked_components(values, top_n)
    if not ranked:
        st.caption("No anonymized PCA components available.")
        return
    max_abs = max(abs(value) for _, value in ranked) or 1.0
    rows: list[str] = []
    for name, value in ranked:
        width = min(max(abs(value) / max_abs * 100.0, 0.0), 100.0)
        sign = "negative" if value < 0 else "positive"
        safe_name = html.escape(name)
        rows.append(
            f"<div class='fg-pca-row'><span class='fg-pca-name'>{safe_name}</span>"
            f"<span class='fg-pca-bar'><span class='{sign}' style='width:{width:.1f}%'></span></span>"
            f"<span class='fg-pca-value'>{value:+.4f}</span></div>"
        )
    st.markdown(
        "<div class='fg-pca-title'>Largest active PCA signals</div>" + "".join(rows),
        unsafe_allow_html=True,
    )
    st.caption("Bars compare magnitude within this snapshot; PCA components are anonymized.")


def _render_model_drivers(service: Any, transaction: dict[str, float], top_n: int = 5) -> None:
    """Show global model-important PCA features with current transaction values."""
    drivers: list[tuple[str, float, float]] = []
    try:
        importance = service.feature_importance()
        if isinstance(importance, dict) and importance.get("available"):
            raw_features = importance.get("features", [])
            if isinstance(raw_features, list):
                for item in raw_features:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("feature", "")).split("__")[-1]
                    if name not in transaction or not name.startswith("V"):
                        continue
                    weight = float(item.get("importance", 0.0))
                    current_value = float(transaction.get(name, 0.0))
                    if _is_finite(weight) and _is_finite(current_value):
                        drivers.append((name, weight, current_value))
                    if len(drivers) >= top_n:
                        break
    except Exception:  # noqa: BLE001 - key-driver snapshot is supplementary UI only
        drivers = []

    if not drivers:
        _render_pca_snapshot(transaction, top_n)
        return

    max_weight = max(weight for _, weight, _ in drivers) or 1.0
    rows: list[str] = []
    for name, weight, current_value in drivers[:top_n]:
        width = min(max(weight / max_weight * 100.0, 0.0), 100.0)
        safe_name = html.escape(name)
        rows.append(
            f"<div class='fg-driver-row'><span class='fg-driver-name'>{safe_name}</span>"
            f"<span class='fg-driver-meta'>Current {current_value:+.4f} · "
            f"Global importance {weight:.4f}</span>"
            f"<span class='fg-driver-bar'><span style='width:{width:.1f}%'></span></span></div>"
        )
    st.markdown(
        "<div class='fg-pca-title'>Top model-important PCA components</div>" + "".join(rows),
        unsafe_allow_html=True,
    )
    st.caption(
        "Ranked by saved global model importance; current value shown. "
        "This is not per-prediction SHAP attribution."
    )


def _render_transaction_summary(values: dict[str, float], features: list[str]) -> None:
    """Compact above-the-fold summary of currently staged transaction inputs."""
    amount = values.get("Amount", 0.0) if _is_finite(values.get("Amount", 0.0)) else 0.0
    time_value = values.get("Time", 0.0) if _is_finite(values.get("Time", 0.0)) else 0.0
    pca_count = sum(1 for name in features if name.startswith("V") and _is_finite(values.get(name, 0.0)))
    k1, k2, k3 = st.columns(3, gap="small")
    k1.metric("Amount", f"${float(amount):,.2f}")
    k2.metric("Time", f"{float(time_value):,.2f}s")
    k3.metric("PCA components", f"{pca_count} / 28" if pca_count != 1 else "1 / 28")
    _render_pca_snapshot(values)


def _render_risk_meter(probability: float | None, threshold: float, risk: str) -> None:
    """Render an accessible horizontal risk meter with a threshold marker."""
    has_probability = probability is not None and _is_finite(probability)
    probability_pct = min(max(float(probability or 0.0) * 100.0, 0.0), 100.0) if has_probability else 0.0
    threshold_pct = min(max(float(threshold) * 100.0, 0.0), 100.0) if _is_finite(threshold) else 50.0
    fill_class = _risk_tone(risk) if has_probability else "neutral"
    value_label = f"{probability_pct:.2f}%" if has_probability else "n/a"
    st.markdown(
        f"<div class='fg-risk-meter-wrap'>"
        f"<div class='fg-risk-meter-labels'><span>0%</span>"
        f"<span class='fg-risk-meter-value'>Fraud probability {value_label}</span>"
        f"<span>100%</span></div>"
        f"<div class='fg-risk-meter' role='meter' aria-valuemin='0' aria-valuemax='100' "
        f"aria-valuenow='{probability_pct:.2f}' aria-label='Fraud probability'>"
        f"<div class='fg-risk-meter-fill fg-risk-meter-fill-{fill_class}' style='width:{probability_pct:.2f}%'></div>"
        f"<span class='fg-risk-threshold' style='left:{threshold_pct:.2f}%' "
        f"data-label='Threshold {threshold_pct:.1f}%'></span></div></div>",
        unsafe_allow_html=True,
    )


def _render_risk_assessment_card(service: Any, threshold: float, result: dict[str, Any] | None) -> None:
    """Right-hand executive risk verdict card for Tab 1."""
    active_threshold = float(getattr(service, "threshold", threshold))
    if not _is_finite(active_threshold):
        active_threshold = 0.5

    with st.container(border=True):
        st.markdown("<div class='fg-section-kicker'>Live risk assessment</div>", unsafe_allow_html=True)
        st.subheader("Risk Verdict")

        if not result:
            st.markdown(
                "<div class='fg-verdict fg-verdict-neutral'>AWAITING TRANSACTION ANALYSIS</div>",
                unsafe_allow_html=True,
            )
            st.caption("Choose a scenario or enter transaction details, then click Analyze Transaction.")
            _render_risk_meter(None, active_threshold, RISK_UNKNOWN)
            render_badge("LOW / MEDIUM / HIGH RISK PENDING", "neutral")
            render_badge("Class pending", "neutral")
            st.caption(
                f"Model: {getattr(service, 'model_name', 'unknown')} · "
                f"v{getattr(service, 'model_version', 'unknown')} · threshold {active_threshold:.2f}"
            )
            return

        predicted = int(result.get("predicted", 0))
        probability = result.get("probability")
        has_probability = probability is not None and _is_finite(probability)
        probability_value = float(probability) if has_probability else None
        risk = str(result.get("risk", RISK_UNKNOWN))
        label = str(result.get("label", _label(predicted)))
        transaction = result.get("transaction", {})
        if not isinstance(transaction, dict):
            transaction = {}
        thr = float(result.get("threshold", active_threshold))

        verdict_text = "🚨 FRAUDULENT TRANSACTION" if predicted == 1 else "✅ LEGITIMATE TRANSACTION"
        verdict_tone = "danger" if predicted == 1 else "ok"
        verdict_class = verdict_tone
        st.markdown(
            f"<div class='fg-verdict fg-verdict-{verdict_class}'>{html.escape(verdict_text)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Model classification: **{label}** · result for last analyzed transaction")

        k1, k2, k3 = st.columns(3, gap="small")
        if has_probability and probability_value is not None:
            k1.metric(
                "Fraud probability",
                f"{probability_value:.2%}",
                help="Model-estimated probability that this transaction is fraudulent.",
            )
        else:
            k1.metric("Fraud probability", "n/a", help="This model does not expose predict_proba; binary output only.")
        k2.metric("Decision", label)
        k3.metric("Risk level", risk)

        pill_cols = st.columns(3, gap="small")
        with pill_cols[0]:
            render_badge(verdict_text.replace("🚨 ", "").replace("✅ ", ""), verdict_tone)
        with pill_cols[1]:
            render_badge(f"{risk.upper()} RISK", _risk_tone(risk))
        with pill_cols[2]:
            render_badge(f"CLASS {predicted}", "neutral")

        _render_risk_meter(probability_value, thr, risk)

        if has_probability and probability_value is not None:
            cmp = "≥" if probability_value >= thr else "<"
            metadata = getattr(service, "metadata", {}) or {}
            target_mapping = metadata.get("target_mapping", TARGET_MAPPING_DEFAULT)
            if not isinstance(target_mapping, dict):
                target_mapping = TARGET_MAPPING_DEFAULT
            legitimate_name = html.escape(str(target_mapping.get("0", "legitimate")))
            fraudulent_name = html.escape(str(target_mapping.get("1", "fraudulent")))
            st.markdown(
                f"<div class='fg-muted'>Decision: probability {probability_value:.4f} {cmp} "
                f"threshold {thr} → <strong>{html.escape(label)}</strong>. "
                f"Target mapping: 0 = {legitimate_name}, 1 = {fraudulent_name}.</div>",
                unsafe_allow_html=True,
            )

        st.caption(
            f"Model: {getattr(service, 'model_name', 'unknown')} · "
            f"v{getattr(service, 'model_version', 'unknown')} · threshold {thr}"
        )
        _render_model_drivers(service, transaction)
        st.warning(PREDICTION_DISCLAIMER)


def render_single_transaction_tab(service: Any, features: list[str], threshold: float,
                                  samples: dict[str, dict[str, float]]) -> None:
    st.subheader("Single Transaction Prediction")
    st.caption(
        "Numeric features only. **V1–V28 are anonymized PCA components** (no real "
        "cardholder identity/name/number). No real card numbers or sensitive "
        "cardholder details are accepted or stored."
    )

    legit = samples["legitimate"]
    fraud = samples["fraudulent"]

    # Initialize widget state once; scenario controls replace, not alter, model inputs.
    for name in features:
        st.session_state.setdefault(_widget_key(name), float(legit.get(name, 0.0)))

    # Prominent quick-test scenario bar.
    scenario_cols = st.columns(4, gap="small")
    if scenario_cols[0].button("✅ Legitimate Sample", width="stretch", key="btn_legit"):
        _reset_single(legit, features)
        st.rerun()
    if scenario_cols[1].button("🚨 Fraudulent Sample", width="stretch", key="btn_fraud"):
        _reset_single(fraud, features)
        st.rerun()
    if scenario_cols[2].button("🎲 Random Test Case", width="stretch", key="btn_random"):
        _reset_single(_random_test_case(legit, features), features)
        st.rerun()
    if scenario_cols[3].button("↺ Reset", width="stretch", key="btn_clear"):
        _reset_single({name: 0.0 for name in features}, features)
        st.rerun()

    st.caption(
        "Scenarios use clearly-labeled, non-sensitive anonymized test data or synthetic "
        "values. No real cardholder data. Random Test Case does not retrain or alter the model."
    )

    left, right = st.columns([1.15, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("<div class='fg-section-kicker'>Transaction input studio</div>", unsafe_allow_html=True)
            st.markdown("#### Primary transaction controls")

            with st.form("single_transaction_form", clear_on_submit=False):
                primary_cols = st.columns(2, gap="small")
                if "Amount" in features:
                    primary_cols[0].number_input(
                        "Amount ($)",
                        key=_widget_key("Amount"),
                        min_value=0.0,
                        step=0.01,
                        format="%.10f",
                        help="Transaction amount in dollars.",
                    )
                if "Time" in features:
                    primary_cols[1].number_input(
                        "Time (seconds)",
                        key=_widget_key("Time"),
                        min_value=0.0,
                        step=0.01,
                        format="%.10f",
                        help="Seconds since first transaction.",
                    )

                ordered = [name for name in ("Time", "Amount") if name in features] + [
                    name for name in features if name not in ("Time", "Amount")
                ]
                v_features = [name for name in ordered if name.startswith("V")]

                with st.expander("Advanced: Anonymized PCA Components (V1–V28)", expanded=False):
                    st.caption(
                        "V1–V28 are anonymized numeric components from PCA; exact meanings are not disclosed."
                    )
                    for row_start in range(0, len(v_features), 4):
                        row = st.columns(4, gap="small")
                        for offset, name in enumerate(v_features[row_start:row_start + 4]):
                            row[offset].number_input(
                                name,
                                key=_widget_key(name),
                                step=0.0001,
                                format="%.10f",
                            )

                submitted = st.form_submit_button("🔍 Analyze Transaction", type="primary", width="stretch")

            current_values = _current_feature_values(features)
            _render_transaction_summary(current_values, features)

        if submitted:
            # ---- gather + validate (matching backend TransactionFeatures) ---- #
            raw: dict[str, float] = {}
            errors: list[str] = []
            for name in features:
                val = st.session_state.get(_widget_key(name))
                if val is None or not _is_finite(val):
                    errors.append(f"{name}: required finite number")
                    continue
                if name in ("Time", "Amount") and float(val) < 0:
                    errors.append(f"{name}: must be ≥ 0")
                    continue
                raw[name] = float(val)

            missing = [name for name in features if name not in raw]
            for name in missing:
                if not any(name in error for error in errors):
                    errors.append(f"{name}: missing")

            if errors:
                st.session_state.pop("single_last_result", None)
                st.error("Please fix validation errors:\n\n- " + "\n- ".join(errors))
            else:
                feature_dict = raw
                # Reuse backend Pydantic schema for exact validation parity.
                if TransactionFeatures is not None:
                    try:
                        feature_dict = TransactionFeatures(**raw).to_feature_dict()
                    except Exception as exc:  # noqa: BLE001
                        st.session_state.pop("single_last_result", None)
                        st.error(f"Schema validation failed: {exc}")
                        feature_dict = {}

                if feature_dict:
                    try:
                        predicted, probability = service.predict(feature_dict)
                    except Exception as exc:  # noqa: BLE001
                        st.session_state.pop("single_last_result", None)
                        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
                    else:
                        predicted = int(predicted)
                        thr = float(getattr(service, "threshold", threshold))
                        risk = risk_level(probability, thr, predicted)
                        label = _label(predicted)
                        st.session_state["single_last_result"] = {
                            "predicted": predicted,
                            "probability": probability,
                            "risk": risk,
                            "label": label,
                            "transaction": feature_dict,
                            "threshold": thr,
                        }
                        st.session_state["single_last_transaction"] = feature_dict

    with right:
        _render_risk_assessment_card(service, threshold, st.session_state.get("single_last_result"))


def _risk_tone(risk: str) -> str:
    return {RISK_HIGH: "danger", RISK_MEDIUM: "warn", RISK_LOW: "ok"}.get(risk, "neutral")


# --------------------------------------------------------------------------- #
# Tab 2 — Batch CSV Scoring
# --------------------------------------------------------------------------- #
def render_batch_tab(service: Any, features: list[str], threshold: float) -> None:
    st.subheader("Batch CSV Scoring")
    st.caption(
        "Upload a CSV containing at least the required feature columns "
        f"({len(features)}): `Time`, `V1`–`V28`, `Amount`. A `Class` target column "
        "and any extra columns are allowed and ignored for scoring."
    )

    with st.expander("Required schema", expanded=False):
        schema_df = pd.DataFrame(
            {"column": features, "type": ["number"] * len(features),
             "constraints": ["finite" if f not in ("Time", "Amount") else "finite, ≥ 0"
                             for f in features]}
        )
        st.dataframe(schema_df, width="stretch", hide_index=True)
        st.markdown(
            "Reuses the backend `TransactionFeatures` rules: numeric, finite, "
            "no NaN/inf, `Time` ≥ 0, `Amount` ≥ 0. Exact feature order is applied "
            "by the loaded pipeline."
        )

    # Build an in-memory sample; no repository or raw credit-card CSV is needed.
    sample_bundle = load_sample_transactions(features)
    sample_rows: list[dict[str, float]] = []
    for sample_name in ("legitimate", "fraudulent"):
        sample_source = sample_bundle.get(sample_name, {})
        sample_rows.append({name: float(sample_source.get(name, 0.0)) for name in features})
    sample_template_csv = pd.DataFrame(sample_rows, columns=features).to_csv(index=False).encode("utf-8")

    upload_col, template_col = st.columns([1.45, 1], gap="large")
    with upload_col:
        uploaded = st.file_uploader(
            "Drag and drop transactions CSV here",
            type=["csv"],
            key="batch_csv",
            help="CSV must contain Time, V1–V28, Amount. Class and extra columns are optional.",
        )
    with template_col:
        st.download_button(
            "⬇️ Download Sample CSV Template",
            data=sample_template_csv,
            file_name="fraudguard_sample_transactions.csv",
            mime="text/csv",
            key="batch_sample_template_download",
            width="stretch",
        )
        st.caption(
            "Two clearly-labeled anonymized sample rows · no real cardholder data. "
            "Upload the downloaded CSV or your own CSV with all required columns."
        )

    if uploaded is None:
        st.info("Upload a CSV to score transactions in bulk, or download the sample template to test in one click.")
        return

    try:
        raw_bytes = uploaded.getvalue()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not parse CSV: {type(exc).__name__}: {exc}")
        return

    if df.empty:
        st.warning("CSV has no data rows.")
        return

    # ---- schema validation ------------------------------------------------ #
    missing_cols = [c for c in features if c not in df.columns]
    extra_cols = [c for c in df.columns if c not in features]
    target_present = "Class" in df.columns

    if missing_cols:
        st.error(
            f"Schema validation failed — missing required column(s): {missing_cols}. "
            f"Required: {features}."
        )
        st.dataframe(df.head(20), width="stretch")
        return

    extra_info = [c for c in extra_cols if c != "Class"]
    if extra_info:
        st.info(f"Extra column(s) ignored for scoring: {extra_info}")
    if target_present:
        st.caption("A `Class` target column was detected; it is ignored for scoring.")

    work = df.copy()
    # coerce numeric; non-numeric -> NaN
    for c in features:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    feat_block = work[features].astype(float)
    invalid_mask = feat_block.isna().any(axis=1) | ~np.isfinite(feat_block.to_numpy(dtype=float)).all(axis=1)
    neg_time = work["Time"].fillna(-1) < 0 if "Time" in work.columns else pd.Series(False, index=work.index)
    neg_amount = work["Amount"].fillna(-1) < 0 if "Amount" in work.columns else pd.Series(False, index=work.index)
    invalid_mask = invalid_mask | neg_time | neg_amount

    n_total = len(work)
    n_invalid = int(invalid_mask.sum())

    if n_invalid:
        st.warning(
            f"{n_invalid} of {n_total} row(s) failed validation (non-numeric / NaN / inf / "
            "negative Time/Amount) and were not scored."
        )

    valid = work.loc[~invalid_mask, features].astype(float)

    # ---- bulk prediction using the loaded pipeline ----------------------- #
    thr = float(getattr(service, "threshold", threshold))
    scored = score_feature_frame(service, valid.reset_index(drop=True), features)

    # assemble output frame aligned to original rows
    out = df.copy()
    out["fraud_probability"] = np.nan
    out["predicted_class"] = pd.NA
    out["label"] = "Invalid"
    out["risk_level"] = RISK_UNKNOWN
    out["threshold"] = thr

    if len(valid):
        valid_positions = np.where(~invalid_mask.to_numpy())[0]
        proba_vals = scored["fraud_probability"].to_numpy(dtype=float)
        pred_vals = scored["predicted_class"].to_numpy(dtype=int)
        label_vals = scored["label"].to_numpy(dtype=object)
        risk_vals = scored["risk_level"].to_numpy(dtype=object)
        out.loc[out.index[valid_positions], "fraud_probability"] = proba_vals
        out.loc[out.index[valid_positions], "predicted_class"] = pred_vals
        out.loc[out.index[valid_positions], "label"] = label_vals
        out.loc[out.index[valid_positions], "risk_level"] = risk_vals

    # ---- KPIs ------------------------------------------------------------ #
    scored_mask = out["label"].isin([LABEL_LEGITIMATE, LABEL_FRAUDULENT])
    n_scored = int(scored_mask.sum())
    n_flagged = int(out["predicted_class"].eq(1).fillna(False).sum())
    n_legitimate = int(out["predicted_class"].eq(0).fillna(False).sum())
    denom = n_scored if n_scored else (n_total if n_total else 1)
    fraud_rate = (n_flagged / denom) * 100.0
    scored_probabilities = pd.to_numeric(
        out.loc[scored_mask, "fraud_probability"], errors="coerce"
    ).dropna()
    avg_fraud_risk_pct = float(scored_probabilities.mean() * 100.0) if len(scored_probabilities) else 0.0

    k1, k2, k3, k4 = st.columns(4, gap="small")
    k1.metric("Total Scanned", f"{n_total:,}")
    k2.metric("Legitimate Count", f"{n_legitimate:,}")
    k3.metric("Flagged Fraud", f"{n_flagged:,}", help="predicted_class == 1 (probability ≥ threshold)")
    k4.metric("Avg Fraud Risk %", f"{avg_fraud_risk_pct:.3f}%", help="Mean fraud probability among scored rows")
    st.caption(
        f"Scored / invalid: {n_scored:,} / {n_invalid:,} · "
        f"Flagged-fraud rate: {fraud_rate:.3f}% · Threshold: {thr} · "
        f"Unscored rows remain labeled Invalid."
    )

    st.caption(f"Decision threshold: {thr} · model {getattr(service,'model_name','unknown')} "
               f"v{getattr(service,'model_version','unknown')}")

    # ---- interactive filtered results table ------------------------------ #
    st.markdown("#### Results")
    fc1, fc2, fc3 = st.columns([1, 1.4, 1])
    flagged_only = fc1.checkbox("Show Flagged Fraud Only", value=False, key="batch_flagged_only")
    risk_choices = sorted(out["risk_level"].dropna().unique().tolist())
    risk_sel = fc2.multiselect("Risk level", risk_choices, default=risk_choices, key="batch_risk")
    prob_min, prob_max = fc3.slider("Probability range", 0.0, 1.0, (0.0, 1.0), key="batch_prob")

    label_choices = sorted(out["label"].dropna().unique().tolist())
    label_sel = st.multiselect("Label", label_choices, default=label_choices, key="batch_label")

    query = st.text_input("Filter text (any column)", key="batch_query", placeholder="search…")

    view = out.copy()
    if flagged_only:
        view = view[view["predicted_class"].eq(1).fillna(False)]
    if risk_sel:
        view = view[view["risk_level"].isin(risk_sel)]
    if label_sel:
        view = view[view["label"].isin(label_sel)]
    prob_series = pd.to_numeric(view["fraud_probability"], errors="coerce")
    view = view[prob_series.isna() | prob_series.between(prob_min, prob_max)]
    if query.strip():
        q = query.strip().lower()
        mask = view.astype(str).apply(lambda col: col.str.lower().str.contains(q, na=False)).any(axis=1)
        view = view[mask]

    st.caption(f"Showing {len(view):,} of {n_total:,} rows")
    st.dataframe(
        view, width="stretch", hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn(
                "fraud_probability", min_value=0.0, max_value=1.0, format="%.4f"
            ),
        },
    )

    # ---- download -------------------------------------------------------- #
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Predictions CSV",
        data=csv_bytes,
        file_name="fraudguard_predictions.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
    st.warning(PREDICTION_DISCLAIMER)


# --------------------------------------------------------------------------- #
# Tab 3 — Model Performance & EDA Reports
# --------------------------------------------------------------------------- #
METRIC_KEYS = [
    ("ROC-AUC", "roc_auc"),
    ("PR-AUC", "pr_auc"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-Score", "f1"),
    ("Accuracy", "accuracy"),
]

REQUIRED_MODELS = [
    "Logistic Regression", "Decision Tree", "Random Forest", "SVM (LinearSVC)", "XGBoost",
]


def _fmt(v: Any, nd: int = 4) -> str:
    try:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return "Not available"
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "Not available"


def _confusion_df(cm: Any) -> pd.DataFrame | None:
    try:
        arr = np.array(cm, dtype=float)
        if arr.shape != (2, 2):
            return None
        return pd.DataFrame(
            arr,
            index=["Actual 0 · Legitimate", "Actual 1 · Fraud"],
            columns=["Predicted 0 · Legitimate", "Predicted 1 · Fraud"],
        )
    except Exception:  # noqa: BLE001
        return None


def render_performance_tab(service: Any) -> None:
    st.subheader("Model Performance & EDA Reports")
    st.caption(
        "Reads directly from `backend/artifacts/evaluation_metrics.json` and "
        "`reports/results/`, plus saved charts in `reports/figures/`. "
        "No metrics are fabricated; missing values are shown as “Not available”."
    )

    metrics = service.metrics or load_metrics()
    metadata = service.metadata or {}

    if not metrics:
        st.warning("Saved evaluation metrics are not available (`evaluation_metrics.json`).")
        return

    # ---- model picker + KPIs -------------------------------------------- #
    test_rows = metrics.get("test") or []
    val_rows = metrics.get("validation") or []
    best_model = metrics.get("best_model") or metadata.get("model_name") or "Random Forest"

    test_map = {r.get("model"): r for r in test_rows if isinstance(r, dict)}
    model_names = [m for m in REQUIRED_MODELS if m in test_map] + \
                  [m for m in test_map if m not in REQUIRED_MODELS]
    if not model_names:
        model_names = [best_model]

    st.info(
        f"**Selected production model:** {metadata.get('model_name', best_model)} "
        f"v{metadata.get('model_version','?')} · **Best model (metrics):** {best_model} · "
        f"**Decision threshold:** {_threshold(metadata)}"
    )

    pick = st.selectbox("Model", model_names,
                        index=model_names.index(best_model) if best_model in model_names else 0)
    chosen = test_map.get(pick, {})

    st.markdown("##### Untouched test-set performance")
    cols = st.columns(len(METRIC_KEYS))
    for col, (label, key) in zip(cols, METRIC_KEYS):
        col.metric(label, _fmt(chosen.get(key)))

    split = metrics.get("split", {}) or {}
    ds = metrics.get("dataset", {}) or {}
    d0, d1 = st.columns(2)
    d0.metric("Dataset rows", f"{int(ds.get('rows', 0)):,}" if ds.get("rows") else "Not available")
    d1.metric("Fraud rate", f"{(ds.get('1', 0) / (ds.get('rows', 1) or 1)) * 100:.3f}%"
              if ds.get("rows") else "Not available",
              help="Class 1 / total in source dataset")

    # ---- confusion matrix ----------------------------------------------- #
    st.markdown("##### Confusion matrix (untouched test set)")
    cm = _confusion_df(chosen.get("confusion_matrix"))
    if cm is not None:
        st.dataframe(cm, width="stretch")
        tn, fp = cm.iloc[0, 0], cm.iloc[0, 1]
        fn, tp = cm.iloc[1, 0], cm.iloc[1, 1]
        st.caption(
            f"True negatives={int(tn):,} · False positives={int(fp):,} · "
            f"False negatives={int(fn):,} · True positives={int(tp):,}"
        )
    else:
        st.write("Not available")

    # saved confusion-matrix chart for this model
    cm_img = _match_cm_image(pick)
    if cm_img is not None:
        st.image(str(cm_img), caption=f"Saved confusion matrix — {pick}", width="stretch")

    # ---- validation table ----------------------------------------------- #
    if val_rows:
        st.markdown("##### Validation-set performance")
        val_df = pd.DataFrame(val_rows)
        st.dataframe(val_df, width="stretch", hide_index=True)

    # ---- cross-validation tables ---------------------------------------- #
    st.markdown("##### Cross-validation & tuning tables")
    baseline_cv = metrics.get("baseline_cv") or []
    if baseline_cv:
        st.markdown("**Baseline CV (3-fold StratifiedKFold, scoring=average_precision)**")
        st.dataframe(pd.DataFrame(baseline_cv), width="stretch", hide_index=True)

    tuning = metrics.get("tuning") or {}
    if tuning:
        st.markdown("**Tuned CV (RandomizedSearchCV, scoring=average_precision)**")
        tuning_rows = []
        for model, info in tuning.items():
            if isinstance(info, dict):
                tuning_rows.append({
                    "model": model,
                    "best_cv_pr_auc": info.get("best_cv_pr_auc"),
                    "n_iter": info.get("n_iter"),
                    "cv_folds": info.get("cv_folds"),
                    "tuning_time_seconds": info.get("tuning_time_seconds"),
                    "best_params": json.dumps(info.get("best_params", {})),
                })
        if tuning_rows:
            st.dataframe(pd.DataFrame(tuning_rows), width="stretch", hide_index=True)

    # saved CV report tables in reports/results
    _render_saved_tables()

    # ---- threshold analysis --------------------------------------------- #
    thr = metrics.get("threshold_analysis_validation_only") or metadata.get("threshold_analysis_validation_only")
    if thr:
        st.markdown("##### Threshold analysis (validation only)")
        st.json(thr)
        st.caption(
            "Threshold analysis was performed on the validation set only; the untouched "
            "test set was not used. The backend applies `selected_threshold`."
        )

    # ---- imbalance experiment ------------------------------------------- #
    imb = metrics.get("imbalance_experiment")
    if imb:
        st.markdown("##### Imbalance handling experiment (SMOTE vs class_weight)")
        st.json(imb)

    # ---- feature selection ---------------------------------------------- #
    fs = metrics.get("feature_selection_comparison_validation")
    if fs:
        st.markdown("##### Feature-selection comparison (validation)")
        st.dataframe(pd.DataFrame(fs), width="stretch", hide_index=True)

    fsel = load_feature_selection()
    if fsel:
        with st.expander("Feature-selection detail (`feature_selection.json`)"):
            st.json(fsel)

    # ---- saved figures --------------------------------------------------- #
    st.markdown("##### Saved EDA + evaluation charts (`reports/figures/`)")
    figures = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if not figures:
        st.write("Not available — no PNG figures found in `reports/figures/`.")
    else:
        # optional filter
        names = [f.name for f in figures]
        chosen_figs = st.multiselect("Choose charts", names, default=names, key="fig_pick")
        selected_figures = [fig for fig in figures if fig.name in chosen_figs]
        figure_cols = st.columns(2, gap="medium")
        for i, fig in enumerate(selected_figures):
            with figure_cols[i % 2]:
                st.image(str(fig), caption=fig.stem.replace("_", " "), width="stretch")

    # ---- raw saved reports ---------------------------------------------- #
    st.markdown("##### Raw saved reports (`reports/results/`)")
    if RESULTS_DIR.exists():
        for md in sorted(RESULTS_DIR.glob("*.md")):
            with st.expander(f"📄 {md.name}"):
                st.markdown(_fix_mojibake(md.read_text(encoding="utf-8", errors="replace")))
        for j in sorted(RESULTS_DIR.glob("*.json")):
            with st.expander(f"🧾 {j.name}"):
                try:
                    st.json(_read_json(j))
                except Exception:  # noqa: BLE001
                    st.code(j.read_text(encoding="utf-8", errors="replace"))
    else:
        st.write("Not available — `reports/results/` not found.")


_CM_SLUGS = {
    "Logistic Regression": "cm_logistic_regression",
    "Decision Tree": "cm_decision_tree",
    "Random Forest": "cm_random_forest",
    "SVM (LinearSVC)": "cm_svm_linearsvc",
    "XGBoost": "cm_xgboost",
}


def _match_cm_image(model: str) -> Path | None:
    if not FIGURES_DIR.exists():
        return None
    slug = _CM_SLUGS.get(model)
    if slug:
        p = FIGURES_DIR / f"{slug}.png"
        if p.exists():
            return p
    for p in FIGURES_DIR.glob("cm_*.png"):
        if model.lower().split()[0] in p.stem.lower():
            return p
    return None


_REPORT_TABLES = [
    ("baseline_cv_results.csv", "Baseline CV results"),
    ("tuned_cv_results.csv", "Tuned CV results"),
    ("validation_results.csv", "Validation results"),
    ("test_results.csv", "Test results"),
    ("feature_selection_comparison.csv", "Feature-selection comparison"),
]


def _render_saved_tables() -> None:
    if not RESULTS_DIR.exists():
        return
    for fname, title in _REPORT_TABLES:
        p = RESULTS_DIR / fname
        df = _read_csv_safe(p)
        if df is not None and not df.empty:
            with st.expander(f"📊 {title} — `reports/results/{fname}`"):
                st.dataframe(df, width="stretch", hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 4 — About & Methodology
# --------------------------------------------------------------------------- #
def render_about_tab(service: Any, features: list[str], threshold: float) -> None:
    st.subheader("About & Methodology")
    metadata = service.metadata or {}

    st.markdown(ACADEMIC_PROTOTYPE_NOTICE)

    overview_cols = st.columns(3, gap="medium")
    with overview_cols[0]:
        with st.container(border=True):
            st.markdown("<div class='fg-section-kicker'>Pipeline architecture</div>", unsafe_allow_html=True)
            st.markdown("#### 🧩 Model pipeline")
            st.markdown(
                "**30 ordered numeric inputs** → `pre` → `clf` → fraud probability → "
                "saved **selected_threshold**. Preprocessing scales `Time`/`Amount`; "
                "`V1`–`V28` pass through. Inference reuses `ModelService`."
            )
    with overview_cols[1]:
        with st.container(border=True):
            st.markdown("<div class='fg-section-kicker'>Privacy by construction</div>", unsafe_allow_html=True)
            st.markdown("#### 🔐 PCA anonymization")
            st.markdown(
                "`V1`–`V28` are anonymized principal-component signals. The app does not "
                "accept cardholder names, card numbers, secrets, or real banking details. "
                "No real card data is read or stored."
            )
    with overview_cols[2]:
        with st.container(border=True):
            st.markdown("<div class='fg-section-kicker'>Academic scope</div>", unsafe_allow_html=True)
            st.markdown("#### 🎓 Prototype boundary")
            st.markdown(
                "Educational research prototype; predictions can be wrong. **Not** for real "
                "banking, payment authorization, or fraud decisions. No live payment "
                "integration or regulatory compliance is claimed."
            )

    st.markdown("#### Problem")
    st.markdown(
        "Credit card fraud causes financial loss for cardholders and institutions. "
        "FraudGuard AI trains supervised ML classifiers to identify transactions that "
        "are likely **legitimate** or **potentially fraudulent**. It is an academic "
        "prototype, not a production banking or payment authorization system."
    )

    st.markdown("#### Dataset")
    ds = (service.metrics or {}).get("dataset", {}) if service.metrics else {}
    st.markdown(
        "- **Source:** Credit Card Fraud Detection dataset (commonly distributed via "
        "Kaggle `mlg-ulb/creditcardfraud`). No real cardholder data.\n"
        f"- **Shape:** {int(ds.get('rows', 284807)):,} rows × {int(ds.get('cols', 31))} columns "
        "(`Time`, `V1`–`V28`, `Amount`, `Class`); no missing values.\n"
        "- **Duplicates:** 1,081 duplicate rows removed before splitting.\n"
        "- **Imbalance:** Class 0 = legitimate (284,315), Class 1 = fraudulent (492); "
        "~0.173% fraud.\n"
        "- **`V1`–`V28`:** anonymized PCA components; exact meanings not disclosed.\n"
        "- **`Time`:** seconds since first transaction. **`Amount`:** transaction amount."
    )
    st.caption("Confirm dataset license/usage terms and instructor approval before submission.")

    st.markdown("#### Target labels")
    st.markdown(f"- **0 / {LABEL_LEGITIMATE}** (`{metadata.get('target_mapping', TARGET_MAPPING_DEFAULT).get('0','legitimate')}`)\n"
                f"- **1 / {LABEL_FRAUDULENT}** (`{metadata.get('target_mapping', TARGET_MAPPING_DEFAULT).get('1','fraudulent')}`)")

    st.markdown("#### Architecture")
    st.markdown(
        "**Pipeline (this Streamlit app reuses it unchanged):**\n\n"
        "```\n"
        "raw transaction (30 numeric features)\n"
        "   → preprocessing `pre`: ColumnTransformer(\n"
        "         RobustScaler on [Time, Amount],  passthrough on V1..V28)\n"
        "   → classifier `clf`: RandomForestClassifier (n_estimators=100, max_depth=16,\n"
        "         class_weight='balanced', random_state=42)\n"
        "   → predict_proba[:, 1]  →  fraud probability\n"
        "   → decision: probability ≥ selected_threshold  →  Potentially fraudulent\n"
        "```\n"
        f"The fitted artifact `backend/artifacts/model_pipeline.joblib` "
        f"(**{metadata.get('model_name','Random Forest')} v{metadata.get('model_version','1.0.0')}**) "
        "is loaded once with `@st.cache_resource`. Inference reuses "
        "`backend.app.services.model_service.ModelService` + `TransactionFeatures`."
    )

    st.markdown("#### Feature pipeline")
    st.markdown(
        f"- **Input features ({len(features)}):** `{', '.join(features)}`.\n"
        "- **Order:** exact `feature_names` order from `model_metadata.json`.\n"
        "- **No imputation / no missing values** are performed by this app; inputs "
        "must be finite numbers (`Time` ≥ 0, `Amount` ≥ 0).\n"
        "- **Scaling:** `RobustScaler` on `Time`/`Amount` inside the saved pipeline; "
        "`V1`–`V28` passed through.\n"
        "- **Extra CSV columns** (e.g. `Class`) are ignored for scoring.\n"
        f"- **Decision threshold:** `{threshold}` (`selected_threshold` in metadata).\n"
        "- **Risk tiers (UI convenience):** `High` = probability ≥ threshold; "
        "`Medium` = ≥ threshold×0.5; `Low` = below. The underlying model output is binary."
    )

    st.markdown("#### Model selection & training (unchanged)")
    st.markdown(
        "- **Stratified random split**, `random_state=42`, after dedup: "
        "train 170,235 / val 56,745 / test 56,746 (60/20/20).\n"
        "- **Scoring:** `average_precision` (PR-AUC); **model selection on validation**; "
        "untouched test evaluated once.\n"
        "- **Imbalance:** `class_weight='balanced'`; SMOTE vs class_weight tested inside "
        "training folds only (never on val/test).\n"
        "- **Algorithms compared:** " + "; ".join(ALGORITHMS) + ".\n"
        "- **Feature selection** analyses (mutual information, RFECV, L1) documented; "
        "all-features baseline retained.\n"
        "- **Nothing in `backend/ml/` is modified or retrained by this app; "
        "`backend/artifacts/*` and `reports/` are read-only inputs.**"
    )

    st.markdown("#### Algorithms")
    for a in ALGORITHMS:
        st.markdown(f"- {a}")

    st.markdown("#### Technology stack")
    st.markdown(
        "- **ML:** Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, Joblib\n"
        "- **Backend (reused, unchanged):** FastAPI + Pydantic `app.schemas`, "
        "`app.services.model_service.ModelService`\n"
        "- **Original UI:** React + Vite + TypeScript + React Router + Recharts\n"
        "- **This app:** Streamlit + custom CSS; deployed on **Streamlit Community Cloud**"
    )

    st.markdown("#### Limitations")
    st.markdown(
        "- Predictions can be wrong; **not** the sole basis for financial decisions.\n"
        "- Severe class imbalance; **accuracy can be misleading**. Use precision/recall/"
        "F1/ROC-AUC/PR-AUC and confusion matrices.\n"
        "- Single split/seed; temporal drift not evaluated. Stratified random split used.\n"
        "- No real card numbers or cardholder data processed. No live payment integration. "
        "No regulatory compliance claimed.\n"
        "- Academic prototype; project authorship/academic details omitted unless supplied."
    )

    st.markdown("#### Academic disclaimer")
    st.warning(PREDICTION_DISCLAIMER + " " + PROTOTYPE_BANNER)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def render_sidebar(service: Any, features: list[str], threshold: float) -> None:
    """Clean command-center sidebar; developer details are progressively disclosed."""
    with st.sidebar:
        st.markdown(
            """
            <div class="fg-brand">
                <div class="fg-brand-mark">🛡️</div>
                <div>
                    <div class="fg-brand-title">FraudGuard AI</div>
                    <div class="fg-brand-subtitle">AI SECURITY COMMAND CENTER</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        model_name = str(getattr(service, "model_name", "Random Forest"))
        model_version = str(getattr(service, "model_version", "1.0.0"))
        render_badge(f"{model_name} v{model_version}", "info")

        meta = service.metadata or {}
        active_threshold = float(threshold) if _is_finite(threshold) else 0.5
        active_threshold = min(max(active_threshold, 0.0), 1.0)

        st.markdown("---")
        st.markdown("### Decision Threshold")
        st.slider(
            "Decision Threshold",
            min_value=0.0,
            max_value=1.0,
            value=active_threshold,
            step=0.01,
            format="%.2f",
            disabled=True,
            key="active_decision_threshold_display",
            help="Active saved model threshold. It is read-only in this interface.",
            label_visibility="collapsed",
        )
        st.metric("Active threshold", f"{active_threshold:.2f}")
        st.caption("Read-only · saved classification threshold unchanged.")

        st.markdown(
            "<div class='fg-prototype-note'>🛡️ <strong>Academic prototype</strong><br>"
            "Not for real banking, payment authorization, or fraud decisions. "
            "No real cardholder data.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Input snapshot")
        st.caption(f"{len(features)} numeric features · Time, V1–V28, Amount")
        st.caption("Anonymized PCA components only; no sensitive cardholder fields.")

        with st.expander("Technical & Model Specs", expanded=False):
            st.markdown("**Model**")
            st.markdown(f"- **Name:** {model_name}")
            st.markdown(f"- **Version:** {model_version}")
            st.markdown(f"- **Model type:** {meta.get('model_name', model_name)}")
            st.markdown(f"- **Features:** {len(features)}")
            if meta.get("trained_at"):
                st.markdown(f"- **Trained at:** `{meta['trained_at']}`")

            st.markdown("**Pipeline**")
            st.markdown(
                "`pre` — RobustScaler on Time/Amount + passthrough on V1–V28  \n"
                "→ `clf` classifier → `predict_proba[:, 1]` → saved `selected_threshold`."
            )

            st.markdown("**Target mapping**")
            tgt = meta.get("target_mapping", TARGET_MAPPING_DEFAULT)
            if not isinstance(tgt, dict):
                tgt = TARGET_MAPPING_DEFAULT
            st.markdown(
                f"- `0` = {tgt.get('0', 'legitimate')}  \n"
                f"- `1` = {tgt.get('1', 'fraudulent')}"
            )

            st.markdown("**Required input schema**")
            st.code("Time, V1..V28, Amount  (30 numeric features)", language="text")

            st.markdown("**Read-only artifacts**")
            st.code(
                "backend/artifacts/model_pipeline.joblib\n"
                "backend/artifacts/model_metadata.json\n"
                "backend/artifacts/evaluation_metrics.json\n"
                "backend/artifacts/feature_selection.json",
                language="text",
            )

            # Saved global feature-importance details (`feature_importances_`).
            if hasattr(service, "feature_importance"):
                try:
                    fi = service.feature_importance()
                except Exception:  # noqa: BLE001
                    fi = {"available": False}
                if isinstance(fi, dict) and fi.get("available"):
                    st.markdown("**Feature-importance details**")
                    fi_df = pd.DataFrame(fi.get("features", [])).head(20)
                    st.dataframe(fi_df, width="stretch", hide_index=True)
                    st.caption(f"method: {fi.get('method', 'model.feature_importances_')}")
                    st.caption("Global saved model importance; not per-prediction attribution.")
                else:
                    st.caption("Feature-importance details are not available for this artifact.")

            st.caption("`backend/ml/`, `backend/artifacts/`, `reports/`, and model logic are read-only.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    # Ensure ML inference dependencies are present before loading the artifact.
    missing_deps = missing_inference_modules()
    if missing_deps:
        missing_packages = [
            _INFERENCE_PACKAGES.get(module_name, module_name)
            for module_name in missing_deps
        ]
        missing_imports_text = "\n".join(f"- `{m}`" for m in missing_deps)
        missing_packages_text = "\n".join(f"- `{p}`" for p in missing_packages)
        st.error(
            "This app is missing required model packages.\n\n"
            "**Missing Python imports:**\n"
            + missing_imports_text
            + "\n\n**Required packages for the Streamlit Cloud build:**\n"
            + missing_packages_text
            + "\n\nThe correct PyPI scikit-learn distribution name is "
            "`scikit-learn`; it provides Python import `sklearn`. The wrong "
            "package name is `sklearn`. `scipy` and `joblib` are installed "
            "under their same-named packages.\n\n"
            "Dependencies must be installed from the repository-root "
            "`requirements.txt` next to `streamlit_app.py` during the Cloud "
            "build. The app will not invoke a package installer or install packages at "
            "runtime. Open **Manage app → Reboot** after confirming the latest "
            "`requirements.txt` was pushed to GitHub.\n\n"
            "Confirm **Manage app** settings: repository "
            "`basharatfahad54-del/FraudGuard-AI`, branch `main`, main file "
            "`streamlit_app.py`, and **Python 3.13** in **Advanced settings**. "
            "An app already deployed on another Python version may need to be "
            "redeployed with Python 3.13.\n\n"
            f"Diagnostics: Python `{sys.version.split()[0]}` at `{sys.executable}`. "
            "Check **Manage app → Logs** for a requirements build error."
        )
        st.stop()

    # Keep BLAS/OpenMP thread pools small to stay within the memory limit.
    limit_blas_threads()

    # load cached model service (pipeline + metadata + metrics)
    try:
        service = get_model_service()
    except ImportError as exc:  # noqa: BLE001 - missing Python package
        st.error(
            "Failed to load the model because a Python dependency is missing.\n\n"
            f"`{type(exc).__name__}: {exc}`\n\n"
            "Commit `requirements.txt` to the repository root (next to "
            "`streamlit_app.py`) and click **Manage app → Reboot** in Streamlit Cloud."
        )
        st.stop()
        return
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Failed to load model artifacts.\n\n"
            f"`{type(exc).__name__}: {exc}`\n\n"
            "Ensure `backend/artifacts/model_pipeline.joblib`, "
            "`model_metadata.json`, and `evaluation_metrics.json` are present."
        )
        st.stop()
        return

    features = list(getattr(service, "feature_names", _feature_names(service.metadata)))
    threshold = float(getattr(service, "threshold", _threshold(service.metadata)))
    samples = load_sample_transactions(features)

    render_sidebar(service, features, threshold)

    st.title(APP_TITLE)
    render_disclaimer_banner()

    tab_single, tab_batch, tab_perf, tab_about = st.tabs([
        "🔎 Single Transaction Prediction",
        "📥 Batch CSV Scoring",
        "📊 Model Performance & EDA Reports",
        "ℹ️ About & Methodology",
    ])

    with tab_single:
        render_single_transaction_tab(service, features, threshold, samples)
    with tab_batch:
        render_batch_tab(service, features, threshold)
    with tab_perf:
        render_performance_tab(service)
    with tab_about:
        render_about_tab(service, features, threshold)


if __name__ == "__main__":
    main()
