"""Unit tests for Phase 11 Ridge, Lasso, ElasticNet, and Polynomial pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from homepredict.features.engineering import ENGINEERED_NUMERICAL_FEATURES
from homepredict.models.elastic_net import build_elastic_net_pipeline
from homepredict.models.lasso import build_lasso_pipeline
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)
from homepredict.models.polynomial import build_polynomial_pipeline
from homepredict.models.ridge import build_ridge_pipeline


def _sample_phase11_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in SELECTED_NUMERICAL_FEATURES:
        data[col] = rng.integers(1, 2000, size=n)
    for col in SELECTED_CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B", "C"], size=n)
    data["YrSold"] = rng.integers(2006, 2011, size=n)
    data["HalfBath"] = rng.integers(0, 2, size=n)
    data["BsmtFullBath"] = rng.integers(0, 2, size=n)
    data["BsmtHalfBath"] = rng.integers(0, 2, size=n)
    data["SalePrice"] = 50000 + 80 * data["GrLivArea"] + rng.normal(0, 3000, size=n)
    return pd.DataFrame(data)


def test_phase11_pipelines_fit_and_predict() -> None:
    df = _sample_phase11_df(30)
    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"]
    num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES

    for builder in [
        build_ridge_pipeline,
        build_lasso_pipeline,
        build_elastic_net_pipeline,
        build_polynomial_pipeline,
    ]:
        pipe = builder(num_cols, SELECTED_CATEGORICAL_FEATURES)
        pipe.fit(X.iloc[:24], y.iloc[:24])
        preds = pipe.predict(X.iloc[24:])
        assert preds.shape == (6,)
        assert np.isfinite(preds).all()
