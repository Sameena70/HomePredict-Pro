"""Automated API tests for Phase 13 FastAPI Prediction Service."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from homepredict.api.dependencies import get_model_bundle
from homepredict.api.exceptions import ModelLoadError
from homepredict.api.main import app
from homepredict.models.inference import predict_sale_price

client = TestClient(app)


def _sample_record() -> dict[str, object]:
    return {
        "GrLivArea": 1710,
        "LotArea": 8450,
        "OverallQual": 7,
        "OverallCond": 5,
        "YearBuilt": 2003,
        "YearRemodAdd": 2003,
        "TotalBsmtSF": 856,
        "GarageCars": 2,
        "FullBath": 2,
        "TotRmsAbvGrd": 8,
        "YrSold": 2008,
        "HalfBath": 1,
        "BsmtFullBath": 1,
        "BsmtHalfBath": 0,
        "Neighborhood": "CollgCr",
        "HouseStyle": "2Story",
        "KitchenQual": "Gd",
        "ExterQual": "Gd",
        "Foundation": "PConc",
        "MSZoning": "RL",
    }


def test_root_health_and_model_info() -> None:
    r_root = client.get("/")
    assert r_root.status_code == 200
    assert r_root.json()["status"] == "operational"

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_loaded"] is True
    assert r_health.json()["artifact_verified"] is True

    r_info = client.get("/api/v1/model/info")
    assert r_info.status_code == 200
    assert r_info.json()["model_name"] == "Polynomial_Deg2_Ridge"
    assert r_info.json()["feature_count"] == 20


def test_single_and_batch_predictions_match_phase12_inference() -> None:
    rec = _sample_record()
    root = Path(__file__).resolve().parent.parent
    expected = predict_sale_price(pd.DataFrame([rec]), root / "models")["predictions"][0]

    r_single = client.post("/api/v1/predict", json=rec)
    assert r_single.status_code == 200
    assert r_single.json()["predicted_sale_price"] == expected
    assert r_single.json()["currency"] == "USD"

    r_batch = client.post("/api/v1/predict/batch", json={"records": [rec, rec]})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2
    assert r_batch.json()["predictions"][0]["predicted_sale_price"] == expected


def test_validation_rejects_missing_extra_and_invalid_values() -> None:
    rec = _sample_record()

    missing = dict(rec)
    missing.pop("GrLivArea")
    assert client.post("/api/v1/predict", json=missing).status_code == 422

    extra = dict(rec)
    extra["UnexpectedField"] = 123
    assert client.post("/api/v1/predict", json=extra).status_code == 422

    assert client.post("/api/v1/predict/batch", json={"records": []}).status_code == 422
    assert client.post("/api/v1/predict/batch", json={"records": [rec] * 101}).status_code == 422


def test_model_load_failure_returns_503() -> None:
    get_model_bundle.cache_clear()
    with patch("homepredict.api.routes.get_model_bundle", side_effect=ModelLoadError("corrupt")):
        resp = client.get("/health")
        assert resp.status_code == 503
        assert "corrupt" not in resp.text
    get_model_bundle.cache_clear()
