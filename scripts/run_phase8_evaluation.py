"""Entry point for Phase 8 5-Fold Cross-Validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from homepredict.evaluation.cross_validation import run_five_fold_cv
from homepredict.evaluation.reporting import write_phase8_reports
from homepredict.evaluation.visualization import generate_cv_figures


def main() -> int:
    """Run 5-fold cross-validation for SLR and MLR on the training split."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print(f"ERROR: Cleaned dataset not found at {cleaned_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    cv_result = run_five_fold_cv(df, target="SalePrice", test_size=0.2, random_state=42, n_splits=5)

    slr_path = project_root / "reports" / "modeling" / "SIMPLE_REGRESSION_METRICS.json"
    mlr_path = (
        project_root
        / "reports"
        / "modeling"
        / "multiple_regression"
        / "MULTIPLE_REGRESSION_METRICS.json"
    )
    slr_test = (
        json.loads(slr_path.read_text(encoding="utf-8"))["test_metrics"]
        if slr_path.exists()
        else None
    )
    mlr_test = (
        json.loads(mlr_path.read_text(encoding="utf-8"))["test_metrics"]
        if mlr_path.exists()
        else None
    )

    phase8_dir = project_root / "reports" / "phase8"
    figures = generate_cv_figures(cv_result, phase8_dir / "figures")
    write_phase8_reports(cv_result, figures, phase8_dir, slr_test=slr_test, mlr_test=mlr_test)

    print("=== Phase 8 5-Fold Cross-Validation Complete ===")
    print(cv_result.summary_metrics.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
