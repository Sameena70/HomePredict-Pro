"""Main entry point for Phase 4 Exploratory Data Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.eda.bivariate import KEY_NUMERICAL_FEATURES, analyze_categorical_target
from homepredict.eda.correlation import (
    compute_target_correlations,
    find_high_collinearity_pairs,
)
from homepredict.eda.missing_analysis import analyze_missing
from homepredict.eda.outlier_analysis import detect_iqr_outliers
from homepredict.eda.overview import compute_overview
from homepredict.eda.reporting import write_eda_reports
from homepredict.eda.univariate import summarize_categorical, summarize_numerical
from homepredict.eda.visualization import generate_eda_figures


def main() -> int:
    """Run the full modular EDA pipeline and save tables, figures, and reports."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "ames_housing_raw.csv"
    if not raw_path.exists():
        print(f"ERROR: Raw dataset not found at {raw_path}", file=sys.stderr)
        return 1

    eda_dir = project_root / "reports" / "eda"
    tables_dir = eda_dir / "tables"
    figures_dir = eda_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)

    overview = compute_overview(df, target_col="SalePrice")
    num_summary = summarize_numerical(df)
    cat_summary = summarize_categorical(df)
    missing_df = analyze_missing(df)
    corr_df = compute_target_correlations(df, target_col="SalePrice")
    collinear_df = find_high_collinearity_pairs(df, target_col="SalePrice", threshold=0.75)
    cat_target_df = analyze_categorical_target(df, target_col="SalePrice")
    outliers_df = detect_iqr_outliers(df, ["SalePrice"] + KEY_NUMERICAL_FEATURES)

    num_summary.to_csv(tables_dir / "numerical_summary.csv", index=False)
    cat_summary.to_csv(tables_dir / "categorical_summary.csv", index=False)
    missing_df.to_csv(tables_dir / "missing_summary.csv", index=False)
    corr_df.to_csv(tables_dir / "target_correlations.csv", index=False)
    cat_target_df.to_csv(tables_dir / "categorical_target_summary.csv", index=False)
    outliers_df.to_csv(tables_dir / "outlier_summary.csv", index=False)

    figures = generate_eda_figures(df, missing_df, corr_df, figures_dir)
    write_eda_reports(
        eda_dir=eda_dir,
        overview=overview,
        num_summary=num_summary,
        cat_summary=cat_summary,
        missing_df=missing_df,
        corr_df=corr_df,
        collinear_df=collinear_df,
        outliers_df=outliers_df,
        figures=figures,
    )

    print("EDA complete. Outputs written to reports/eda/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
