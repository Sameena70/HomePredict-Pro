"""Structured exception handling for the HomePredict Pro API."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger("homepredict.api")


class ModelLoadError(RuntimeError):
    """Raised when the packaged model artifact fails to load or verify."""


class PredictionError(RuntimeError):
    """Raised when model inference fails or produces invalid output."""


def register_exception_handlers(app: FastAPI) -> None:
    """Register clean, non-leaking JSON exception handlers."""

    @app.exception_handler(ModelLoadError)
    async def handle_model_load_error(_: Request, exc: ModelLoadError) -> JSONResponse:
        logger.error("Model load error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Model service is currently unavailable."},
        )

    @app.exception_handler(PredictionError)
    async def handle_prediction_error(_: Request, exc: PredictionError) -> JSONResponse:
        logger.error("Prediction error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Prediction failed due to an internal model error."},
        )
