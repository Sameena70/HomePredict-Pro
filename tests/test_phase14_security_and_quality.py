"""Phase 14 security, reproducibility, and baseline artifact tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import joblib
from fastapi.testclient import TestClient

from homepredict.api.main import app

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


def test_api_rejects_nan_infinity_and_empty_body() -> None:
    rec = _sample_record()
    for bad_val in ["NaN", "Infinity", "-Infinity"]:
        bad = dict(rec)
        bad["GrLivArea"] = bad_val
        resp = client.post("/api/v1/predict", json=bad)
        assert resp.status_code == 422

    assert client.post("/api/v1/predict", content=b"{bad json").status_code == 422
    assert client.post("/api/v1/predict", json={}).status_code == 422


def test_api_no_permissive_cors_and_no_path_leakage() -> None:
    resp = client.get("/", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in resp.headers

    no_raise_client = TestClient(app, raise_server_exceptions=False)
    with patch("homepredict.api.routes.get_model_bundle", side_effect=RuntimeError("C:\\secret")):
        err = no_raise_client.get("/health")
        assert err.status_code == 500
        assert "C:\\secret" not in err.text


def test_repeated_predictions_deterministic_with_unique_uuids() -> None:
    rec = _sample_record()
    r1 = client.post("/api/v1/predict", json=rec).json()
    r2 = client.post("/api/v1/predict", json=rec).json()
    assert r1["predicted_sale_price"] == r2["predicted_sale_price"]
    assert r1["prediction_id"] != r2["prediction_id"]


def test_baseline_artifact_exists_and_loads() -> None:
    root = Path(__file__).resolve().parent.parent
    base_path = root / "models" / "homepredict_mlr_baseline_v1.joblib"
    assert base_path.exists()
    model = joblib.load(base_path)
    assert model is not None
