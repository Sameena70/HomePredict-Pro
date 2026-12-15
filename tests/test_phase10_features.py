"""Unit tests for Phase 10 feature engineering and transformations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from homepredict.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    PropertyFeatureEngineer,
)
from homepredict.features.transformation import LogFeatureTransformer


def _sample_eng_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "GrLivArea": [1500, 2000, 0],
            "TotalBsmtSF": [800, 0, 500],
            "LotArea": [5000, 8000, 3000],
            "YrSold": [2010, 2008, 2009],
            "YearBuilt": [2000, 1990, 2010],
            "YearRemodAdd": [2005, 1995, 2009],
            "FullBath": [2, 2, 1],
            "HalfBath": [1, 0, 1],
            "BsmtFullBath": [1, 0, 0],
            "BsmtHalfBath": [0, 1, 0],
            "GarageCars": [2, 0, 1],
        }
    )


def test_property_feature_engineer_preserves_shape_and_values() -> None:
    df = _sample_eng_df()
    out = PropertyFeatureEngineer().fit_transform(df)
    assert len(out) == len(df)
    assert all(c in out.columns for c in ENGINEERED_NUMERICAL_FEATURES)
    assert out.loc[0, "TotalLivingAndBsmtSF"] == 2300
    assert out.loc[2, "HouseAgeAtSale"] == 0
    assert out.loc[1, "HasGarage"] == 0
    assert not out[ENGINEERED_NUMERICAL_FEATURES].isna().any().any()


def test_log_feature_transformer_handles_zeros_safely() -> None:
    df = _sample_eng_df()
    out = LogFeatureTransformer(["GrLivArea", "TotalBsmtSF"]).fit_transform(df)
    assert np.isfinite(out[["GrLivArea", "TotalBsmtSF"]].to_numpy()).all()
    assert out.loc[2, "GrLivArea"] == 0.0
