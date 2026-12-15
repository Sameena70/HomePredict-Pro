"""Entry point for Phase 7 Multiple Linear Regression."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from homepredict.models.multiple_regression import train_multiple_linear_regression
from homepredict.models.multiple_reporting import write_mlr_reports
from homepredict.models.multiple_visualization import generate_mlr_figures


def main() -> int:
    """Run Multiple Linear Regression training, evaluation, visualization, and reporting."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print(f"ERROR: Cleaned dataset not found at {cleaned_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    result = train_multiple_linear_regression(
        df, target="SalePrice", test_size=0.2, random_state=42
    )

    slr_metrics_path = project_root / "reports" / "modeling" / "SIMPLE_REGRESSION_METRICS.json"
    slr_metrics = (
        json.loads(slr_metrics_path.read_text(encoding="utf-8"))
        if slr_metrics_path.exists()
        else None
    )
    slr_r2 = slr_metrics["test_metrics"]["r2"] if slr_metrics else None
    slr_rmse = slr_metrics["test_metrics"]["rmse"] if slr_metrics else None

    mlr_dir = project_root / "reports" / "modeling" / "multiple_regression"
    figures = generate_mlr_figures(result, slr_r2, slr_rmse, mlr_dir / "figures")
    write_mlr_reports(result, figures, mlr_dir, slr_metrics=slr_metrics)

    print("=== Multiple Linear Regression Complete ===")
    print(f"Encoded features: {len(result.feature_names_out)}")
    print(
        f"Train R2: {result.train_metrics['r2']:.4f} | RMSE: ${result.train_metrics['rmse']:,.2f}"
    )
    print(f"Test  R2: {result.test_metrics['r2']:.4f} | RMSE: ${result.test_metrics['rmse']:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
