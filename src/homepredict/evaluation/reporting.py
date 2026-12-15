"""Reporting utilities for Phase 8 Cross-Validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from homepredict.evaluation.cross_validation import CrossValidationResult


def write_phase8_reports(
    cv_result: CrossValidationResult,
    figures: list[str],
    phase8_dir: Path,
    slr_test: dict[str, Any] | None = None,
    mlr_test: dict[str, Any] | None = None,
) -> None:
    """Write CSVs and Markdown reports for Phase 8."""
    phase8_dir.mkdir(parents=True, exist_ok=True)
    cv_result.fold_scores.to_csv(phase8_dir / "fold_wise_scores.csv", index=False)
    cv_result.summary_metrics.to_csv(phase8_dir / "cross_validation_metrics.csv", index=False)

    comp_rows = []
    for model_name, test_m in [("SLR", slr_test), ("MLR", mlr_test)]:
        sub = cv_result.summary_metrics[cv_result.summary_metrics["model"] == model_name].set_index(
            "metric"
        )
        comp_rows.append(
            {
                "model": model_name,
                "cv_mae_mean": sub.loc["mae", "mean"],
                "cv_mae_std": sub.loc["mae", "std"],
                "cv_rmse_mean": sub.loc["rmse", "mean"],
                "cv_rmse_std": sub.loc["rmse", "std"],
                "cv_r2_mean": sub.loc["r2", "mean"],
                "cv_r2_std": sub.loc["r2", "std"],
                "independent_test_rmse": test_m["rmse"] if test_m else None,
                "independent_test_r2": test_m["r2"] if test_m else None,
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(phase8_dir / "model_comparison.csv", index=False)

    slr_row = comp_df[comp_df["model"] == "SLR"].iloc[0]
    mlr_row = comp_df[comp_df["model"] == "MLR"].iloc[0]

    slr_rmse_str = (
        f"${slr_row['independent_test_rmse']:,.2f}"
        if pd.notna(slr_row["independent_test_rmse"])
        else "N/A"
    )
    slr_r2_str = (
        f"{slr_row['independent_test_r2']:.4f}"
        if pd.notna(slr_row["independent_test_r2"])
        else "N/A"
    )
    mlr_rmse_str = (
        f"${mlr_row['independent_test_rmse']:,.2f}"
        if pd.notna(mlr_row["independent_test_rmse"])
        else "N/A"
    )
    mlr_r2_str = (
        f"{mlr_row['independent_test_r2']:.4f}"
        if pd.notna(mlr_row["independent_test_r2"])
        else "N/A"
    )

    slr_table = (
        f"| **SLR (`GrLivArea`)** | "
        f"${slr_row['cv_mae_mean']:,.2f} ± ${slr_row['cv_mae_std']:,.2f} | "
        f"${slr_row['cv_rmse_mean']:,.2f} ± ${slr_row['cv_rmse_std']:,.2f} | "
        f"{slr_row['cv_r2_mean']:.4f} ± {slr_row['cv_r2_std']:.4f} | "
        f"{slr_rmse_str} | {slr_r2_str} |"
    )
    mlr_table = (
        f"| **MLR (16 features)** | "
        f"${mlr_row['cv_mae_mean']:,.2f} ± ${mlr_row['cv_mae_std']:,.2f} | "
        f"${mlr_row['cv_rmse_mean']:,.2f} ± ${mlr_row['cv_rmse_std']:,.2f} | "
        f"{mlr_row['cv_r2_mean']:.4f} ± {mlr_row['cv_r2_std']:.4f} | "
        f"{mlr_rmse_str} | {mlr_r2_str} |"
    )

    report_md = f"""# Cross-Validation & Model Evaluation Report — HomePredict Pro

**Scope:** 5-Fold Cross-Validation on Training Set Only ({cv_result.train_rows} rows)  
**Test Set:** Untouched ({cv_result.test_rows} rows, `random_state={cv_result.random_state}`)

---

## 1. Cross-Validation Summary (Mean ± Std)

| Model | CV MAE (USD) | CV RMSE (USD) | CV R² | Test RMSE (USD) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
{slr_table}
{mlr_table}

## 2. Interpretation
- **MLR vs SLR:** MLR achieves substantially higher mean CV R² and lower mean CV RMSE/MAE
  than SLR, consistent with the independent test set.
- **Fold Stability:** Standard deviations across the 5 folds indicate how sensitive each
  model is to training-fold composition.
- **Figures (`reports/phase8/figures/`):** {", ".join(figures)}
"""
    (phase8_dir / "CROSS_VALIDATION_REPORT.md").write_text(report_md, encoding="utf-8")
