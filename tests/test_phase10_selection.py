"""Unit tests for Phase 10 feature selection and CV experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from homepredict.evaluation.feature_experiments import run_feature_experiments_cv
from homepredict.features.selection import compute_feature_relevance
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def _sample_phase10_df(n: int = 50) -> pd.DataFrame:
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


def test_compute_feature_relevance_returns_expected_columns() -> None:
    df = _sample_phase10_df(40)
    rel = compute_feature_relevance(df, df["SalePrice"], SELECTED_NUMERICAL_FEATURES)
    assert len(rel) == len(SELECTED_NUMERICAL_FEATURES)
    assert {"feature", "pearson_corr", "abs_corr", "mutual_info"}.issubset(rel.columns)


def test_run_feature_experiments_cv_runs_all_candidates() -> None:
    df = _sample_phase10_df(50)
    fold_df, summary_df = run_feature_experiments_cv(df, test_size=0.2, random_state=42, n_splits=5)
    assert len(summary_df) == 6
    assert len(fold_df) == 30
    assert np.isfinite(summary_df[["cv_mae_mean", "cv_rmse_mean", "cv_r2_mean"]].to_numpy()).all()
