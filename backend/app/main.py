"""FraudGuard AI FastAPI application.

Loads the saved model pipeline once at startup and exposes the prediction API.
"""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

from app.api.routes import router
from app.core.config import BACKEND_DIR, settings
from app.core.logging import RequestContextMiddleware, configure_logging
from app.services.model_service import ModelService


def _resolve(path: str) -> str:
    from pathlib import Path

    p = Path(path)
    if not p.is_absolute():
        p = BACKEND_DIR / p
    return str(p)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = ModelService(
        artifact_path=_resolve(settings.model_artifact_path),
        metadata_path=_resolve(settings.model_metadata_path),
        metrics_path=_resolve(settings.metrics_path),
    )
    service.load()
    app.state.model_service = service
    yield


def create_app() -> FastAPI:
    configure_logging(settings.log_level)
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="FraudGuard AI academic prototype API.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(request: Request, exc: RequestValidationError):
        errors = _sanitize_for_json(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": errors})

    app.include_router(router)
    return app


def _sanitize_for_json(obj):
    """Remove non-finite floats and non-serializable values from error payloads."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items() if k != "ctx" or isinstance(v, (dict, list, str, int, float, bool))}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


app = create_app()
