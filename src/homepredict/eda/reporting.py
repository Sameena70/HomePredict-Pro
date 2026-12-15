"""EDA summary JSON and Markdown report generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def write_eda_reports(
    eda_dir: Path,
    overview: dict[str, Any],
    num_summary: pd.DataFrame,
    cat_summary: pd.DataFrame,
    missing_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    collinear_df: pd.DataFrame,
    outliers_df: pd.DataFrame,
    figures: list[str],
) -> None:
    """Write EDA_SUMMARY.json and EDA_REPORT.md to reports/eda/."""
    sp = num_summary[num_summary["column"] == "SalePrice"].iloc[0].to_dict()
    gr = num_summary[num_summary["column"] == "GrLivArea"].iloc[0].to_dict()

    summary_payload = {
        "overview": overview,
        "sale_price_stats": sp,
        "gr_liv_area_stats": gr,
        "top_5_correlations": corr_df.head(5).to_dict(orient="records"),
        "missing_columns_count": int(len(missing_df)),
        "high_collinearity_pairs": collinear_df.to_dict(orient="records"),
        "figures_generated": figures,
    }
    (eda_dir / "EDA_SUMMARY.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    top_corr_lines = "\n".join(
        f"- `{r['feature']}`: {r['correlation']:.4f}" for _, r in corr_df.head(8).iterrows()
    )
    collinear_lines = (
        "\n".join(
            f"- `{r['feature_1']}` & `{r['feature_2']}`: {r['correlation']:.4f}"
            for _, r in collinear_df.iterrows()
        )
        if not collinear_df.empty
        else "- None above |r| >= 0.75"
    )
    outlier_lines = "\n".join(
        f"- `{r['column']}`: {r['outlier_count']} ({r['outlier_pct']}%)"
        for _, r in outliers_df.iterrows()
    )

    report = f"""# Exploratory Data Analysis Report — HomePredict Pro

**Dataset:** `data/raw/ames_housing_raw.csv`  
**Status:** Phase 4 Complete (Read-Only Analysis; Raw Data Unmodified)

---

## 1. Dataset Overview
- **Dimensions:** {overview["rows"]} rows × {overview["columns"]} columns
        "- **Feature Types:** "
        f"{overview["numerical_count"]} numerical, {overview["categorical_count"]} categorical\n"
        f"- **Duplicates:** {overview["duplicate_rows"]} duplicate rows\n"
        f"- **Identifier Column:** `{", ".join(overview["identifier_columns"])}` "
        "(must be excluded from modeling)"

## 2. Target Distribution (`SalePrice`)
- **Mean:** ${sp["mean"]:,.2f} | **Median:** ${sp["median"]:,.2f} | **Std:** ${sp["std"]:,.2f}
- **Range:** ${sp["min"]:,.0f} – ${sp["max"]:,.0f} (IQR: ${sp["iqr"]:,.2f})
- **Skewness:** {sp["skewness"]} | **Kurtosis:** {sp["kurtosis"]}
- **Observation:** `SalePrice` is right-skewed; log transformation (`log1p`)
  should be evaluated in Phase 10.

## 3. Initial SLR Candidate (`GrLivArea`)
- **Mean:** {gr["mean"]:,.2f} sq ft | **Median:** {gr["median"]:,.2f} sq ft
- **Range:** {gr["min"]:,.0f} – {gr["max"]:,.0f} sq ft | **Skewness:** {gr["skewness"]}

## 4. Top Numerical Correlations with `SalePrice`
{top_corr_lines}

## 5. Multicollinearity Indicators (|r| >= 0.75)
{collinear_lines}

## 6. Missing-Value Observations
- **Total Missing:** {overview["total_missing"]} values across {len(missing_df)} columns.
- High-missingness columns (`PoolQC`, `MiscFeature`, `Alley`, `Fence`, `FireplaceQu`,
  `Garage*`, `Bsmt*`) largely reflect structural absence of features.

## 7. IQR-Based Outlier Observations
{outlier_lines}
- Note: Extreme `GrLivArea` (> 4,000 sq ft) with low `SalePrice` should be
  investigated in Phase 9 diagnostics before any removal decision.

## 8. Generated Artifacts
- **Tables:** `reports/eda/tables/` (`numerical_summary.csv`, `categorical_summary.csv`,
  `missing_summary.csv`, `target_correlations.csv`, `categorical_target_summary.csv`,
  `outlier_summary.csv`)
- **Figures:** `reports/eda/figures/` ({", ".join(figures)})
"""
    (eda_dir / "EDA_REPORT.md").write_text(report, encoding="utf-8")
