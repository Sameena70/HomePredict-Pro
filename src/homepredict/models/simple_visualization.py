"""Visualization helpers for Simple Linear Regression."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from homepredict.models.simple_regression import SimpleRegressionResult


def generate_slr_figures(result: SimpleRegressionResult, figures_dir: Path) -> list[str]:
    """Generate and save the 5 required Simple Linear Regression visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    x_train_vals = result.X_train[result.predictor].to_numpy()
    x_test_vals = result.X_test[result.predictor].to_numpy()
    x_all = np.concatenate([x_train_vals, x_test_vals])
    x_line = np.linspace(x_all.min(), x_all.max(), 200)
    y_line = result.model.intercept_ + result.model.coef_[0] * x_line

    # 1. Training scatter + fitted line
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(x_train_vals, result.y_train, alpha=0.5, label="Train Actuals", color="#2b5c8f")
    ax.plot(x_line, y_line, color="#c0392b", linewidth=2, label="Fitted Regression Line")
    ax.set_title("Simple Linear Regression — Training Set")
    ax.set_xlabel(f"{result.predictor} (sq ft)")
    ax.set_ylabel(f"{result.target} (USD)")
    ax.legend()
    fig.tight_layout()
    p1 = figures_dir / "slr_train_regression_line.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Test scatter + fitted line
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(x_test_vals, result.y_test, alpha=0.6, label="Test Actuals", color="#27ae60")
    ax.plot(x_line, y_line, color="#c0392b", linewidth=2, label="Fitted Regression Line")
    ax.set_title("Simple Linear Regression — Test Set")
    ax.set_xlabel(f"{result.predictor} (sq ft)")
    ax.set_ylabel(f"{result.target} (USD)")
    ax.legend()
    fig.tight_layout()
    p2 = figures_dir / "slr_test_regression_line.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Combined actuals + fitted line
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(x_train_vals, result.y_train, alpha=0.4, label="Train", color="#2b5c8f")
    ax.scatter(x_test_vals, result.y_test, alpha=0.6, label="Test", color="#27ae60")
    ax.plot(x_line, y_line, color="#c0392b", linewidth=2, label="Fitted Line")
    ax.set_title("Simple Linear Regression — Combined Train & Test")
    ax.set_xlabel(f"{result.predictor} (sq ft)")
    ax.set_ylabel(f"{result.target} (USD)")
    ax.legend()
    fig.tight_layout()
    p3 = figures_dir / "slr_combined_regression_line.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Actual vs Predicted (Test)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(result.y_test, result.y_test_pred, alpha=0.6, color="#2b5c8f")
    lims = [
        min(result.y_test.min(), result.y_test_pred.min()),
        max(result.y_test.max(), result.y_test_pred.max()),
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_title("Test Set: Actual vs Predicted SalePrice")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    ax.legend()
    fig.tight_layout()
    p4 = figures_dir / "slr_actual_vs_predicted.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. Prediction errors (Test residuals)
    errors = result.y_test.to_numpy() - result.y_test_pred
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.histplot(errors, kde=True, ax=ax, color="#8e44ad")
    ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title("Test Set Prediction Errors (Actual - Predicted)")
    ax.set_xlabel("Prediction Error (USD)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    p5 = figures_dir / "slr_prediction_errors.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5.name)

    return saved
