"""Strict Pydantic request and response schemas for HomePredict Pro API."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("Value must be finite (no NaN or Infinity).")
    return v


class PropertyFeaturesRequest(BaseModel):
    """Strict input schema matching Phase 12 feature_schema.json (20 required fields)."""

    model_config = ConfigDict(extra="forbid")

    GrLivArea: float = Field(..., gt=0)
    LotArea: float = Field(..., gt=0)
    OverallQual: int = Field(..., ge=1, le=10)
    OverallCond: int = Field(..., ge=1, le=10)
    YearBuilt: int = Field(..., ge=1800, le=2100)
    YearRemodAdd: int = Field(..., ge=1800, le=2100)
    TotalBsmtSF: float = Field(..., ge=0)
    GarageCars: float = Field(..., ge=0)
    FullBath: int = Field(..., ge=0)
    TotRmsAbvGrd: int = Field(..., ge=1)
    YrSold: int = Field(..., ge=1900, le=2100)
    HalfBath: int = Field(..., ge=0)
    BsmtFullBath: float = Field(..., ge=0)
    BsmtHalfBath: float = Field(..., ge=0)
    Neighborhood: str = Field(..., min_length=1)
    HouseStyle: str = Field(..., min_length=1)
    KitchenQual: str = Field(..., min_length=1)
    ExterQual: str = Field(..., min_length=1)
    Foundation: str = Field(..., min_length=1)
    MSZoning: str = Field(..., min_length=1)

    @field_validator(
        "GrLivArea",
        "LotArea",
        "TotalBsmtSF",
        "GarageCars",
        "BsmtFullBath",
        "BsmtHalfBath",
    )
    @classmethod
    def validate_finite_floats(cls, v: float) -> float:
        return _check_finite(v)


class BatchPredictionRequest(BaseModel):
    """Batch prediction request with safe min/max record bounds."""

    model_config = ConfigDict(extra="forbid")
    records: list[PropertyFeaturesRequest] = Field(..., min_length=1, max_length=100)


class RootResponse(BaseModel):
    application_name: str
    description: str
    version: str
    status: str
    docs_url: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    model_version: str
    artifact_verified: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    algorithm: str
    polynomial_degree: int
    ridge_alpha: float
    target: str
    target_unit: str
    training_samples: int
    feature_count: int
    status: str


class PredictionResponse(BaseModel):
    prediction_id: str
    model_name: str
    model_version: str
    predicted_sale_price: float
    currency: str = "USD"
    target: str = "SalePrice"
    timestamp_utc: str
    status: str = "success"


class BatchPredictionResponse(BaseModel):
    model_name: str
    model_version: str
    count: int
    currency: str = "USD"
    target: str = "SalePrice"
    timestamp_utc: str
    predictions: list[PredictionResponse]
