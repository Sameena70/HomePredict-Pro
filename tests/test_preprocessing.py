"""Unit tests for Phase 5 data cleaning and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from homepredict.preprocessing.cleaning import clean_ames_dataset
from homepredict.preprocessing.pipeline import build_preprocessing_pipeline
from homepredict.preprocessing.validation import validate_raw_dataframe


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Id": [1, 2, 3],
            "GrLivArea": [1500, 2000, 1200],
            "LotFrontage": [60.0, np.nan, 70.0],
            "GarageYrBlt": [2000.0, np.nan, 1995.0],
            "PoolQC": [np.nan, "Ex", np.nan],
            "Electrical": ["SBrkr", np.nan, "FuseA"],
            "SalePrice": [200000, 250000, 150000],
        }
    )


def test_validate_raw_dataframe_passes() -> None:
    validate_raw_dataframe(_sample_df())


def test_validate_raw_dataframe_rejects_nonpositive_target() -> None:
    df = _sample_df()
    df.loc[0, "SalePrice"] = 0
    with pytest.raises(ValueError, match="non-positive"):
        validate_raw_dataframe(df)


def test_clean_ames_dataset_separates_id_and_target() -> None:
    cleaned, X, y, decisions = clean_ames_dataset(_sample_df())
    assert "Id" not in cleaned.columns
    assert "Id" not in X.columns
    assert "SalePrice" not in X.columns
    assert len(X) == len(y) == 3
    assert cleaned.isna().sum().sum() == 0
    assert "PoolQC" in decisions["structural_none_categorical"]
    assert "GarageYrBlt" in decisions["structural_zero_numerical"]


def test_build_preprocessing_pipeline_transforms_without_leakage() -> None:
    _, X, _, _ = clean_ames_dataset(_sample_df())
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    pipe = build_preprocessing_pipeline(num_cols, cat_cols)
    transformed = pipe.fit_transform(X.iloc[:2])
    assert transformed.shape[0] == 2
    test_transformed = pipe.transform(X.iloc[2:])
    assert test_transformed.shape[0] == 1
    assert test_transformed.shape[1] == transformed.shape[1]
