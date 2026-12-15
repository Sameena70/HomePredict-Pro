"""Unit tests for Phase 7 Multiple Linear Regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    train_multiple_linear_regression,
)
from homepredict.models.multiple_reporting import write_mlr_reports


def _sample_mlr_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in SELECTED_NUMERICAL_FEATURES:
        data[col] = rng.integers(1, 2000, size=n)
    for col in SELECTED_CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B", "C"], size=n)
    data["SalePrice"] = 50000 + 80 * data["GrLivArea"] + rng.normal(0, 3000, size=n)
    return pd.DataFrame(data)


def test_mlr_rejects_missing_feature() -> None:
    df = _sample_mlr_df().drop(columns=["OverallQual"])
    with pytest.raises(ValueError, match="Missing required columns"):
        train_multiple_linear_regression(df)


def test_mlr_reproducible_and_handles_unseen_categories() -> None:
    df = _sample_mlr_df(30)
    r1 = train_multiple_linear_regression(df, test_size=0.2, random_state=42)
    r2 = train_multiple_linear_regression(df, test_size=0.2, random_state=42)

    assert len(r1.X_train) == 24
    assert len(r1.X_test) == 6
    assert np.isfinite(r1.y_test_pred).all()
    assert r1.test_metrics["r2"] == r2.test_metrics["r2"]
    assert len(r1.coefficients) == len(r1.feature_names_out)

    unseen_row = r1.X_test.iloc[[0]].copy()
    unseen_row["Neighborhood"] = "UNSEEN_CATEGORY"
    pred = r1.pipeline.predict(unseen_row)
    assert pred.shape == (1,)
    assert np.isfinite(pred).all()


def test_write_mlr_reports_creates_expected_files(tmp_path: Path) -> None:
    df = _sample_mlr_df(30)
    res = train_multiple_linear_regression(df, test_size=0.2, random_state=42)
    write_mlr_reports(res, ["fig1.png"], tmp_path)

    assert (tmp_path / "MULTIPLE_REGRESSION_METRICS.json").exists()
    assert (tmp_path / "COEFFICIENT_INTERPRETATION.json").exists()
    assert (tmp_path / "MULTIPLE_LINEAR_REGRESSION_REPORT.md").exists()
    assert (tmp_path / "FEATURE_SELECTION_SUMMARY.md").exists()
    assert (tmp_path / "predictions" / "multiple_regression_predictions.csv").exists()
