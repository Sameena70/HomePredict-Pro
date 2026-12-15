"""Unit tests for Phase 9 Regression Diagnostics & Statistical Analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from homepredict.evaluation.diagnostics import compute_numerical_vif, run_phase9_diagnostics
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
)


def _sample_diag_df(n: int = 60) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {}
    for col in SELECTED_NUMERICAL_FEATURES:
        data[col] = rng.integers(1, 2000, size=n)
    for col in SELECTED_CATEGORICAL_FEATURES:
        data[col] = rng.choice(["A", "B", "C"], size=n)
    data["SalePrice"] = 50000 + 80 * data["GrLivArea"] + rng.normal(0, 3000, size=n)
    ids = pd.Series(np.arange(1, n + 1), name="Id")
    return pd.DataFrame(data), ids


def test_compute_numerical_vif_returns_all_features() -> None:
    df, _ = _sample_diag_df(60)
    vif_df = compute_numerical_vif(df[SELECTED_NUMERICAL_FEATURES])
    assert len(vif_df) == len(SELECTED_NUMERICAL_FEATURES)
    assert (vif_df["vif"] >= 1.0).all()


def test_run_phase9_diagnostics_creates_all_outputs(tmp_path: Path) -> None:
    df, ids = _sample_diag_df(60)
    res = run_phase9_diagnostics(df, ids, tmp_path, test_size=0.2, random_state=42)

    assert set(res["assumption_tests"]["model"].unique()) == {"SLR", "MLR"}
    assert len(res["assumption_tests"]) == 8
    assert (tmp_path / "residual_statistics.csv").exists()
    assert (tmp_path / "assumption_tests.csv").exists()
    assert (tmp_path / "vif_results.csv").exists()
    assert (tmp_path / "influence_diagnostics.csv").exists()
    assert (tmp_path / "diagnostic_summary.csv").exists()
    assert (tmp_path / "REGRESSION_DIAGNOSTICS_REPORT.md").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 8
