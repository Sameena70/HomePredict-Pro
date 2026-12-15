"""Visualization helpers for Phase 8 Cross-Validation."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from homepredict.evaluation.cross_validation import CrossValidationResult


def generate_cv_figures(cv_result: CrossValidationResult, figures_dir: Path) -> list[str]:
    """Generate fold-wise and summary CV comparison charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []
    df = cv_result.fold_scores

    # 1. Fold-wise R2 comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="fold", y="r2", hue="model", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.0)
    ax.set_title("5-Fold Cross-Validation: Fold-Wise R² Comparison (SLR vs MLR)")
    ax.set_xlabel("Fold")
    ax.set_ylabel("R² Score")
    fig.tight_layout()
    p1 = figures_dir / "cv_fold_r2_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Fold-wise RMSE comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="fold", y="rmse", hue="model", ax=ax, palette="Set1")
    ax.set_title("5-Fold Cross-Validation: Fold-Wise RMSE Comparison (SLR vs MLR)")
    ax.set_xlabel("Fold")
    ax.set_ylabel("RMSE (USD)")
    fig.tight_layout()
    p2 = figures_dir / "cv_fold_rmse_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Mean R2 with standard deviation
    r2_sum = cv_result.summary_metrics[cv_result.summary_metrics["metric"] == "r2"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(
        r2_sum["model"],
        r2_sum["mean"],
        yerr=r2_sum["std"],
        capsize=6,
        color=["#66c2a5", "#fc8d62"],
    )
    ax.set_ylim(0, 1.0)
    ax.set_title("5-Fold CV: Mean R² with Standard Deviation")
    ax.set_ylabel("R² Score")
    fig.tight_layout()
    p3 = figures_dir / "cv_mean_r2_std.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Mean RMSE with standard deviation
    rmse_sum = cv_result.summary_metrics[cv_result.summary_metrics["metric"] == "rmse"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(
        rmse_sum["model"],
        rmse_sum["mean"],
        yerr=rmse_sum["std"],
        capsize=6,
        color=["#66c2a5", "#fc8d62"],
    )
    ax.set_title("5-Fold CV: Mean RMSE with Standard Deviation")
    ax.set_ylabel("RMSE (USD)")
    fig.tight_layout()
    p4 = figures_dir / "cv_mean_rmse_std.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved
