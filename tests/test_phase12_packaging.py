"""Unit and integration tests for Phase 12 Model Packaging & Artifact Management."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from homepredict.models.inference import (
    load_packaged_model,
    predict_sale_price,
    validate_input_dataframe,
)
from homepredict.models.packaging import REQUIRED_RAW_INPUT_FEATURES


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_packaged_artifacts_and_checksum_verify() -> None:
    models_dir = _project_root() / "models"
    pipeline, meta, schema = load_packaged_model(models_dir, verify_checksum=True)
    assert meta["selected_model"]["name"] == "Polynomial_Deg2_Ridge"
    assert meta["dataset"]["holdout_used_for_fitting"] is False
    assert schema["required_features"] == REQUIRED_RAW_INPUT_FEATURES
    assert pipeline is not None


def _sample_input_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "GrLivArea": 1710 + i * 100,
                "LotArea": 8450 + i * 500,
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
            for i in range(n)
        ]
    )[REQUIRED_RAW_INPUT_FEATURES]


def test_predict_sale_price_valid_and_finite() -> None:
    root = _project_root()
    sample = _sample_input_df(5)

    res = predict_sale_price(sample, root / "models")
    assert res["unit"] == "USD"
    assert len(res["predictions"]) == 5
    assert np.isfinite(res["predictions"]).all()


def test_validate_input_rejects_missing_and_extra_columns() -> None:
    root = _project_root()
    _, _, schema = load_packaged_model(root / "models", verify_checksum=True)
    sample = _sample_input_df(2)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        validate_input_dataframe(sample.drop(columns=["GrLivArea"]), schema)

    extra_df = sample.copy()
    extra_df["UnexpectedCol"] = 1
    with pytest.raises(ValueError, match="Unexpected extra columns"):
        validate_input_dataframe(extra_df, schema)
