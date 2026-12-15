"""Unit tests for Phase 11 nested CV and final model selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from homepredict.evaluation.model_experiments import run_nested_cv_experiments
from homepredict.evaluation.model_selection import select_and_evaluate_final_model
from tests.test_phase11_models import _sample_phase11_df


def test_nested_cv_and_selection_end_to_end(tmp_path: Path) -> None:
    df = _sample_phase11_df(60)
    fold_df, summary_df, hp_df = run_nested_cv_experiments(
        df, test_size=0.2, random_state=42, outer_splits=3, inner_splits=2
    )
    assert len(summary_df) == 6
    assert len(fold_df) == 18
    assert not hp_df.empty

    sel = select_and_evaluate_final_model(df, summary_df, tmp_path, test_size=0.2, random_state=42)
    assert sel["train_rows"] == 48
    assert sel["test_rows"] == 12
    assert np.isfinite(list(sel["test_metrics"].values())).all()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4
