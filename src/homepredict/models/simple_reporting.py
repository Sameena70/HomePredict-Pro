"""Reporting utilities for Simple Linear Regression."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from homepredict.models.simple_regression import SimpleRegressionResult


def write_slr_reports(
    result: SimpleRegressionResult,
    figures: list[str],
    modeling_dir: Path,
) -> None:
    """Write SLR metrics JSON, interpretation JSON, predictions CSV, and Markdown report."""
    modeling_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = modeling_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "predictor": result.predictor,
        "target": result.target,
        "test_size": result.test_size,
        "random_state": result.random_state,
        "train_count": int(len(result.X_train)),
        "test_count": int(len(result.X_test)),
        "train_metrics": result.train_metrics,
        "test_metrics": result.test_metrics,
    }
    (modeling_dir / "SIMPLE_REGRESSION_METRICS.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (modeling_dir / "model_interpretation.json").write_text(
        json.dumps(result.interpretation, indent=2), encoding="utf-8"
    )

    train_df = pd.DataFrame(
        {
            "split": "train",
            result.predictor: result.X_train[result.predictor].to_numpy(),
            "actual_SalePrice": result.y_train.to_numpy(),
            "predicted_SalePrice": result.y_train_pred.round(2),
        }
    )
    test_df = pd.DataFrame(
        {
            "split": "test",
            result.predictor: result.X_test[result.predictor].to_numpy(),
            "actual_SalePrice": result.y_test.to_numpy(),
            "predicted_SalePrice": result.y_test_pred.round(2),
        }
    )
    pd.concat([train_df, test_df], ignore_index=True).to_csv(
        pred_dir / "simple_regression_predictions.csv", index=False
    )

    tr = result.train_metrics
    te = result.test_metrics
    interp = result.interpretation
    md = f"""# Simple Linear Regression Report — HomePredict Pro

**Predictor:** `{result.predictor}` | **Target:** `{result.target}`  
**Split:** 80% Train ({len(result.X_train)} rows) / 20% Test ({len(result.X_test)} rows),
`random_state={result.random_state}`

---

## 1. Fitted Equation
`{interp["equation"]}`

- **Intercept:** ${interp["intercept"]:,.2f}
- **Coefficient (`{result.predictor}`):** ${interp["coefficient"]:,.2f} per sq ft
- **Interpretation:** {interp["unit_change_meaning"]}
- **Intercept Note:** {interp["intercept_meaning"]}
- **Caveat:** {interp["extrapolation_warning"]}

## 2. Evaluation Metrics

| Split | MAE (USD) | MSE | RMSE (USD) | R² |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | ${tr["mae"]:,.2f} | {tr["mse"]:,.2f} | ${tr["rmse"]:,.2f} | {tr["r2"]:.4f} |
| **Test** | ${te["mae"]:,.2f} | {te["mse"]:,.2f} | ${te["rmse"]:,.2f} | {te["r2"]:.4f} |

## 3. Generalization & Limitations
- Using a single predictor (`{result.predictor}`) captures overall size-price association
  but omits quality, neighborhood, lot size, and age—motivating Multiple Linear Regression
  in Phase 7.
- Generated figures in `reports/modeling/figures/`: {", ".join(figures)}.
"""
    (modeling_dir / "SIMPLE_LINEAR_REGRESSION_REPORT.md").write_text(md, encoding="utf-8")
