"""Unit tests for Phase 6 Simple Linear Regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from homepredict.models.simple_regression import (
    train_simple_linear_regression,
    validate_single_predictor_data,
)
from homepredict.models.simple_reporting import write_slr_reports


def _sample_slr_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    area = rng.integers(800, 3000, size=20)
    price = 25000 + 100 * area + rng.normal(0, 5000, size=20)
    return pd.DataFrame({"GrLivArea": area, "SalePrice": price.astype(int)})


def test_validate_single_predictor_rejects_missing_col() -> None:
    df = _sample_slr_df().drop(columns=["GrLivArea"])
    with pytest.raises(ValueError, match="not found"):
        validate_single_predictor_data(df)


def test_train_simple_linear_regression_reproducible_and_valid() -> None:
    df = _sample_slr_df()
    r1 = train_simple_linear_regression(df, test_size=0.2, random_state=42)
    r2 = train_simple_linear_regression(df, test_size=0.2, random_state=42)

    assert len(r1.X_train) == 16
    assert len(r1.X_test) == 4
    assert r1.X_train.columns.tolist() == ["GrLivArea"]
    assert np.isfinite(r1.y_test_pred).all()
    assert r1.y_test_pred.shape == (4,)
    assert r1.interpretation["coefficient"] == r2.interpretation["coefficient"]
    assert r1.test_metrics["r2"] == r2.test_metrics["r2"]


def test_write_slr_reports_creates_expected_files(tmp_path: Path) -> None:
    df = _sample_slr_df()
    res = train_simple_linear_regression(df, test_size=0.2, random_state=42)
    write_slr_reports(res, ["fig1.png"], tmp_path)

    assert (tmp_path / "SIMPLE_REGRESSION_METRICS.json").exists()
    assert (tmp_path / "model_interpretation.json").exists()
    assert (tmp_path / "SIMPLE_LINEAR_REGRESSION_REPORT.md").exists()
    assert (tmp_path / "predictions" / "simple_regression_predictions.csv").exists()
