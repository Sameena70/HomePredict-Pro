"""Residual statistics, assumption tests, and diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson


def compute_residual_stats(model_name: str, residuals: np.ndarray) -> dict[str, Any]:
    """Compute summary statistics for model residuals."""
    s = pd.Series(residuals)
    return {
        "model": model_name,
        "mean": round(float(s.mean()), 4),
        "median": round(float(s.median()), 4),
        "std": round(float(s.std(ddof=1)), 4),
        "min": round(float(s.min()), 4),
        "max": round(float(s.max()), 4),
        "skewness": round(float(s.skew()), 4),
        "kurtosis": round(float(s.kurtosis()), 4),
    }


def run_assumption_tests(
    model_name: str, residuals: np.ndarray, exog_with_const: np.ndarray
) -> list[dict[str, Any]]:
    """Run Breusch-Pagan, Shapiro-Wilk, Jarque-Bera, and Durbin-Watson tests."""
    bp_stat, bp_pval, _, _ = het_breuschpagan(residuals, exog_with_const)
    sw_stat, sw_pval = stats.shapiro(residuals)
    jb_stat, jb_pval = stats.jarque_bera(residuals)
    dw_stat = durbin_watson(residuals)

    return [
        {
            "model": model_name,
            "test": "Breusch-Pagan",
            "statistic": round(float(bp_stat), 4),
            "p_value": round(float(bp_pval), 6),
        },
        {
            "model": model_name,
            "test": "Shapiro-Wilk",
            "statistic": round(float(sw_stat), 4),
            "p_value": round(float(sw_pval), 6),
        },
        {
            "model": model_name,
            "test": "Jarque-Bera",
            "statistic": round(float(jb_stat), 4),
            "p_value": round(float(jb_pval), 6),
        },
        {
            "model": model_name,
            "test": "Durbin-Watson",
            "statistic": round(float(dw_stat), 4),
            "p_value": None,
        },
    ]


def generate_residual_plots(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    residuals: np.ndarray,
    figures_dir: Path,
) -> list[str]:
    """Generate actual vs predicted, residuals vs fitted, histogram+KDE, and Q-Q plot."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    prefix = model_name.lower()
    saved: list[str] = []

    # 1. Actual vs Predicted
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(y_true, y_pred, alpha=0.5, color="#2b5c8f")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5)
    ax.set_title(f"{model_name} (Train): Actual vs Predicted SalePrice")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    fig.tight_layout()
    p1 = figures_dir / f"{prefix}_actual_vs_predicted.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Residuals vs Fitted
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(y_pred, residuals, alpha=0.5, color="#27ae60")
    ax.axhline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title(f"{model_name} (Train): Residuals vs Fitted Values")
    ax.set_xlabel("Fitted SalePrice (USD)")
    ax.set_ylabel("Residual (USD)")
    fig.tight_layout()
    p2 = figures_dir / f"{prefix}_residuals_vs_fitted.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Residual Histogram + KDE
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.histplot(residuals, kde=True, ax=ax, color="#8e44ad")
    ax.axvline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title(f"{model_name} (Train): Residual Distribution")
    ax.set_xlabel("Residual (USD)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    p3 = figures_dir / f"{prefix}_residual_histogram.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Normal Q-Q Plot
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sm.qqplot(residuals, line="45", fit=True, ax=ax)
    ax.set_title(f"{model_name} (Train): Normal Q-Q Plot")
    fig.tight_layout()
    p4 = figures_dir / f"{prefix}_qq_plot.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved
