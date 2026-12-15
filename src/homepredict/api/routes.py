"""API routes for HomePredict Pro."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from homepredict.api.config import settings
from homepredict.api.dependencies import get_model_bundle
from homepredict.api.exceptions import PredictionError
from homepredict.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    PropertyFeaturesRequest,
    RootResponse,
)
from homepredict.api.ui import DASHBOARD_HTML

router = APIRouter()


@router.get("/ui", response_class=HTMLResponse, tags=["UI"])
def dashboard() -> HTMLResponse:
    """Serve the interactive HomePredict Pro web dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)


@router.get("/", response_model=RootResponse, tags=["General"])
def root() -> RootResponse:
    """Return basic API metadata and documentation link."""
    return RootResponse(
        application_name=settings.app_name,
        description=settings.description,
        version=settings.app_version,
        status="operational",
        docs_url="/docs",
    )


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Verify model availability and artifact integrity."""
    _, meta, _ = get_model_bundle()
    sel = meta["selected_model"]
    return HealthResponse(
        status="healthy",
        model_loaded=True,
        model_name=sel["name"],
        model_version=sel["version"],
        artifact_verified=True,
    )


@router.get("/api/v1/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info() -> ModelInfoResponse:
    """Return safe model metadata."""
    _, meta, schema = get_model_bundle()
    sel = meta["selected_model"]
    ds = meta["dataset"]
    return ModelInfoResponse(
        model_name=sel["name"],
        model_version=sel["version"],
        algorithm="Polynomial Regression with Ridge Regularization",
        polynomial_degree=sel["hyperparameters"]["degree"],
        ridge_alpha=sel["hyperparameters"]["alpha"],
        target=ds["target"],
        target_unit=ds["target_unit"],
        training_samples=ds["train_rows"],
        feature_count=len(schema["required_features"]),
        status=sel["status"],
    )


@router.post("/api/v1/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(payload: PropertyFeaturesRequest) -> PredictionResponse:
    """Predict residential SalePrice (USD) for a single property."""
    pipeline, meta, schema = get_model_bundle()
    sel = meta["selected_model"]
    df = pd.DataFrame([payload.model_dump()])[schema["required_features"]]

    try:
        preds = pipeline.predict(df)
    except Exception as exc:
        raise PredictionError(str(exc)) from exc

    val = float(preds[0])
    if not np.isfinite(val):
        raise PredictionError("Non-finite prediction returned by model.")

    return PredictionResponse(
        prediction_id=str(uuid.uuid4()),
        model_name=sel["name"],
        model_version=sel["version"],
        predicted_sale_price=round(val, 2),
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


@router.post("/api/v1/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict residential SalePrice (USD) for a batch of properties."""
    pipeline, meta, schema = get_model_bundle()
    sel = meta["selected_model"]
    df = pd.DataFrame([r.model_dump() for r in payload.records])[schema["required_features"]]

    try:
        preds = pipeline.predict(df)
    except Exception as exc:
        raise PredictionError(str(exc)) from exc

    if not np.isfinite(preds).all():
        raise PredictionError("Non-finite predictions returned by model.")

    ts = datetime.now(timezone.utc).isoformat()
    items = [
        PredictionResponse(
            prediction_id=str(uuid.uuid4()),
            model_name=sel["name"],
            model_version=sel["version"],
            predicted_sale_price=round(float(p), 2),
            timestamp_utc=ts,
        )
        for p in preds
    ]
    return BatchPredictionResponse(
        model_name=sel["name"],
        model_version=sel["version"],
        count=len(items),
        timestamp_utc=ts,
        predictions=items,
    )
