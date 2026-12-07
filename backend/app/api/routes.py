"""API routes for FraudGuard AI."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from app.schemas.transaction import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FeatureImportanceResponse,
    PredictionResponse,
    TransactionFeatures,
)

logger = logging.getLogger("fraudguard.api")
router = APIRouter(prefix="/api")

DISCLAIMER = "Academic prototype prediction; do not use as the sole basis for financial decisions."


def _get_service(request: Request):
    service = getattr(request.app.state, "model_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Model service is not available")
    if not service.loaded:
        # Lazy-load fallback for serverless cold starts where lifespan was skipped.
        service.load()
    if not service.loaded:
        raise HTTPException(status_code=503, detail=service.load_error or "Model is not loaded")
    return service


@router.get("/health")
def health(request: Request) -> dict:
    service = getattr(request.app.state, "model_service", None)
    return {
        "status": "ok",
        "app": request.app.title,
        "version": request.app.version,
        "model_loaded": bool(service and service.loaded),
        "model_name": service.model_name if service and service.loaded else None,
        "model_version": service.model_version if service and service.loaded else None,
        "model_error": service.load_error if service else "Model service not initialised",
    }


@router.get("/model-info")
def model_info(request: Request) -> dict:
    service = _get_service(request)
    return {
        "model_name": service.model_name,
        "model_version": service.model_version,
        "target_mapping": service.metadata.get("target_mapping", {"0": "legitimate", "1": "fraudulent"}),
        "threshold": service.threshold,
        "trained_at": service.metadata.get("trained_at"),
        "feature_schema": {
            "order": service.feature_names,
            "count": len(service.feature_names),
            "types": {name: "number" for name in service.feature_names},
            "aliases": {name: name for name in service.feature_names},
        },
        "notes": service.metadata.get("notes", []),
    }


@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, payload: TransactionFeatures) -> PredictionResponse:
    service = _get_service(request)
    request_id = getattr(request.state, "request_id", "unknown")
    try:
        predicted, probability = service.predict(payload.to_feature_dict())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictionResponse(
        request_id=request_id,
        model_name=service.model_name,
        model_version=service.model_version,
        predicted_class=predicted,  # type: ignore[arg-type]
        label="Legitimate" if predicted == 0 else "Potentially fraudulent",
        probability=probability,
        threshold=service.threshold,
        disclaimer=DISCLAIMER,
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: Request, payload: BatchPredictionRequest) -> BatchPredictionResponse:
    service = _get_service(request)
    request_id = getattr(request.state, "request_id", "unknown")
    predictions: list[PredictionResponse] = []
    try:
        for features in payload.transactions:
            predicted, probability = service.predict(features.to_feature_dict())
            predictions.append(
                PredictionResponse(
                    request_id=request_id,
                    model_name=service.model_name,
                    model_version=service.model_version,
                    predicted_class=predicted,  # type: ignore[arg-type]
                    label="Legitimate" if predicted == 0 else "Potentially fraudulent",
                    probability=probability,
                    threshold=service.threshold,
                    disclaimer=DISCLAIMER,
                )
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return BatchPredictionResponse(request_id=request_id, count=len(predictions), predictions=predictions)


@router.get("/metrics")
def metrics(request: Request) -> dict:
    service = getattr(request.app.state, "model_service", None)
    if service is None or not service.metrics:
        raise HTTPException(status_code=404, detail="Saved evaluation metrics are not available")
    return service.metrics


@router.get("/feature-importance", response_model=FeatureImportanceResponse)
def feature_importance(request: Request) -> FeatureImportanceResponse:
    service = _get_service(request)
    result = service.feature_importance()
    return FeatureImportanceResponse(**result)
