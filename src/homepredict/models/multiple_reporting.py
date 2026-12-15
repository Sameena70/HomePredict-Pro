"""Reporting utilities for Multiple Linear Regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from homepredict.models.multiple_regression import MultipleRegressionResult


def write_mlr_reports(
    result: MultipleRegressionResult,
    figures: list[str],
    mlr_dir: Path,
    slr_metrics: dict[str, Any] | None = None,
) -> None:
    """Write MLR metrics JSON, coefficient interpretation JSON, predictions CSV, and reports."""
    mlr_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = mlr_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "numerical_features": result.numerical_features,
        "categorical_features": result.categorical_features,
        "encoded_feature_count": len(result.feature_names_out),
        "target": result.target,
        "test_size": result.test_size,
        "random_state": result.random_state,
        "train_count": int(len(result.X_train)),
        "test_count": int(len(result.X_test)),
        "train_metrics": result.train_metrics,
        "test_metrics": result.test_metrics,
    }
    (mlr_dir / "MULTIPLE_REGRESSION_METRICS.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    interp_payload = {
        "intercept": result.intercept,
        "encoded_feature_count": len(result.feature_names_out),
        "coefficients": result.coefficients,
        "notes": [
            "Numerical features are standardized (mean=0, std=1) on training data; "
            "coefficients represent estimated SalePrice change per 1-SD increase.",
            "Categorical features are one-hot encoded with drop='first'; coefficients "
            "represent differences relative to the dropped reference category.",
            "Coefficients reflect statistical association, not causation.",
        ],
    }
    (mlr_dir / "COEFFICIENT_INTERPRETATION.json").write_text(
        json.dumps(interp_payload, indent=2), encoding="utf-8"
    )

    train_df = pd.DataFrame(
        {
            "split": "train",
            "actual_SalePrice": result.y_train.to_numpy(),
            "predicted_SalePrice": np.round(result.y_train_pred, 2),
        }
    )
    test_df = pd.DataFrame(
        {
            "split": "test",
            "actual_SalePrice": result.y_test.to_numpy(),
            "predicted_SalePrice": np.round(result.y_test_pred, 2),
        }
    )
    pred_df = pd.concat([train_df, test_df], ignore_index=True)
    pred_df["residual"] = (pred_df["actual_SalePrice"] - pred_df["predicted_SalePrice"]).round(2)
    pred_df["abs_error"] = pred_df["residual"].abs().round(2)
    pred_df.to_csv(pred_dir / "multiple_regression_predictions.csv", index=False)

    tr = result.train_metrics
    te = result.test_metrics
    slr_comp = ""
    if slr_metrics:
        ste = slr_metrics["test_metrics"]
        slr_comp = (
            f"\n## 3. Comparison with Phase 6 Simple Linear Regression\n"
            f"- **SLR Test (`GrLivArea` only):** R² = {ste['r2']:.4f}, "
            f"RMSE = ${ste['rmse']:,.2f}, MAE = ${ste['mae']:,.2f}\n"
            f"- **MLR Test ({len(result.numerical_features)} num + "
            f"{len(result.categorical_features)} cat):** R² = {te['r2']:.4f}, "
            f"RMSE = ${te['rmse']:,.2f}, MAE = ${te['mae']:,.2f}\n"
        )

    report_md = f"""# Multiple Linear Regression Report — HomePredict Pro

**Target:** `{result.target}`  
**Split:** 80% Train ({len(result.X_train)}) / 20% Test ({len(result.X_test)}),
`random_state={result.random_state}`  
**Encoded Features:** {len(result.feature_names_out)} | **Intercept:** ${result.intercept:,.2f}

## 1. Evaluation Metrics

| Split | MAE (USD) | MSE | RMSE (USD) | R² |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | ${tr["mae"]:,.2f} | {tr["mse"]:,.2f} | ${tr["rmse"]:,.2f} | {tr["r2"]:.4f} |
| **Test** | ${te["mae"]:,.2f} | {te["mse"]:,.2f} | ${te["rmse"]:,.2f} | {te["r2"]:.4f} |
{slr_comp}
## 2. Generated Figures (`reports/modeling/multiple_regression/figures/`)
{", ".join(figures)}
"""
    (mlr_dir / "MULTIPLE_LINEAR_REGRESSION_REPORT.md").write_text(report_md, encoding="utf-8")

    num_str = ", ".join(result.numerical_features)
    cat_str = ", ".join(result.categorical_features)
    feat_md = f"""# Feature Selection Summary — Phase 7 Multiple Linear Regression

- **Selected Numerical ({len(result.numerical_features)}):** {num_str}
- **Selected Categorical ({len(result.categorical_features)}):** {cat_str}
- **Excluded:** `Id` (identifier), `SalePrice` (target), `GarageArea` (collinear with
  `GarageCars`), `1stFlrSF`/`2ndFlrSF` (overlap with `GrLivArea`), high-sparsity
  structural indicators (`PoolQC`, `MiscFeature`, `Alley`, `Fence`).
"""
    (mlr_dir / "FEATURE_SELECTION_SUMMARY.md").write_text(feat_md, encoding="utf-8")
