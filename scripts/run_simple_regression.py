"""Entry point for Phase 6 Simple Linear Regression (GrLivArea -> SalePrice)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.models.simple_regression import train_simple_linear_regression
from homepredict.models.simple_reporting import write_slr_reports
from homepredict.models.simple_visualization import generate_slr_figures


def main() -> int:
    """Run Simple Linear Regression training, evaluation, visualization, and reporting."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print(f"ERROR: Cleaned dataset not found at {cleaned_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    result = train_simple_linear_regression(
        df, predictor="GrLivArea", target="SalePrice", test_size=0.2, random_state=42
    )

    modeling_dir = project_root / "reports" / "modeling"
    figures = generate_slr_figures(result, modeling_dir / "figures")
    write_slr_reports(result, figures, modeling_dir)

    print("=== Simple Linear Regression Complete ===")
    print(f"Equation: {result.interpretation['equation']}")
    print(
        f"Train R2: {result.train_metrics['r2']:.4f} | RMSE: ${result.train_metrics['rmse']:,.2f}"
    )
    print(f"Test  R2: {result.test_metrics['r2']:.4f} | RMSE: ${result.test_metrics['rmse']:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
