"""Visualization helpers for Multiple Linear Regression."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from homepredict.models.multiple_regression import MultipleRegressionResult


def generate_mlr_figures(
    result: MultipleRegressionResult,
    slr_test_r2: float | None,
    slr_test_rmse: float | None,
    figures_dir: Path,
) -> list[str]:
    """Generate and save Multiple Linear Regression visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. Actual vs Predicted (Test)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(result.y_test, result.y_test_pred, alpha=0.6, color="#2b5c8f")
    lims = [
        min(result.y_test.min(), result.y_test_pred.min()),
        max(result.y_test.max(), result.y_test_pred.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_title("MLR Test Set: Actual vs Predicted SalePrice")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    ax.legend()
    fig.tight_layout()
    p1 = figures_dir / "mlr_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Residual distribution (Test)
    residuals = result.y_test.to_numpy() - result.y_test_pred
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.histplot(residuals, kde=True, ax=ax, color="#8e44ad")
    ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title("MLR Test Set Residual Distribution")
    ax.set_xlabel("Residual (Actual - Predicted, USD)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    p2 = figures_dir / "mlr_residual_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Residuals vs Predicted
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(result.y_test_pred, residuals, alpha=0.6, color="#27ae60")
    ax.axhline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title("MLR Test Set: Residuals vs Predicted SalePrice")
    ax.set_xlabel("Predicted SalePrice (USD)")
    ax.set_ylabel("Residual (USD)")
    fig.tight_layout()
    p3 = figures_dir / "mlr_residuals_vs_predicted.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Train vs Test R2 comparison (and SLR baseline if available)
    labels = ["MLR Train", "MLR Test"]
    r2_vals = [result.train_metrics["r2"], result.test_metrics["r2"]]
    if slr_test_r2 is not None:
        labels.insert(0, "SLR Test (Baseline)")
        r2_vals.insert(0, slr_test_r2)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=labels, y=r2_vals, ax=ax, color="#2b5c8f")
    ax.set_ylim(0, 1.0)
    ax.set_title("R² Performance Comparison")
    ax.set_ylabel("R² Score")
    fig.tight_layout()
    p4 = figures_dir / "mlr_performance_comparison.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Top positive & negative coefficients
    coef_df = pd.DataFrame(result.coefficients).sort_values("coefficient")
    top_neg = coef_df.head(8)
    top_pos = coef_df.tail(8)
    top_df = pd.concat([top_neg, top_pos])
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=top_df, x="coefficient", y="feature", ax=ax, color="#34495e")
    ax.axvline(0, color="#c0392b", linewidth=1)
    ax.set_title("Top Positive and Negative MLR Coefficients (Encoded)")
    ax.set_xlabel("Coefficient Value (USD)")
    ax.set_ylabel("Encoded Feature")
    fig.tight_layout()
    p5 = figures_dir / "mlr_top_coefficients.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5.name)

    return saved
