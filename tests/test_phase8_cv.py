"""Unit tests for Phase 8 5-Fold Cross-Validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from homepredict.evaluation.cross_validation import run_five_fold_cv
from homepredict.evaluation.reporting import write_phase8_reports
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def _sample_cv_df(n: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in SELECTED_NUMERICAL_FEATURES:
        data[col] = rng.integers(1, 2000, size=n)
    for col in SELECTED_CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B", "C"], size=n)
    data["SalePrice"] = 50000 + 80 * data["GrLivArea"] + rng.normal(0, 3000, size=n)
    return pd.DataFrame(data)


def test_five_fold_cv_runs_both_models_on_train_only() -> None:
    df = _sample_cv_df(50)
    res = run_five_fold_cv(df, test_size=0.2, random_state=42, n_splits=5)

    assert res.train_rows == 40
    assert res.test_rows == 10
    assert res.n_splits == 5
    assert set(res.fold_scores["model"].unique()) == {"SLR", "MLR"}
    assert len(res.fold_scores) == 10
    assert np.isfinite(res.fold_scores[["mae", "mse", "rmse", "r2"]].to_numpy()).all()


def test_write_phase8_reports_creates_csv_and_md(tmp_path: Path) -> None:
    df = _sample_cv_df(50)
    res = run_five_fold_cv(df, test_size=0.2, random_state=42, n_splits=5)
    write_phase8_reports(res, ["fig1.png"], tmp_path)

    assert (tmp_path / "fold_wise_scores.csv").exists()
    assert (tmp_path / "cross_validation_metrics.csv").exists()
    assert (tmp_path / "model_comparison.csv").exists()
    assert (tmp_path / "CROSS_VALIDATION_REPORT.md").exists()
