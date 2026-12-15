"""Visualization helpers for HomePredict Pro EDA."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def generate_eda_figures(
    df: pd.DataFrame,
    missing_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Generate and save core EDA figures, returning list of saved filenames."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. SalePrice distribution (Histogram + KDE & Boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df["SalePrice"], kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("SalePrice Distribution (Histogram + KDE)")
    axes[0].set_xlabel("SalePrice (USD)")
    axes[0].set_ylabel("Count")
    sns.boxplot(x=df["SalePrice"], ax=axes[1], color="#2b5c8f")
    axes[1].set_title("SalePrice Boxplot")
    axes[1].set_xlabel("SalePrice (USD)")
    fig.tight_layout()
    p1 = figures_dir / "saleprice_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. GrLivArea vs SalePrice scatter
    fig, ax = plt.subplots(figsize=(7.5, 5))
    sns.scatterplot(data=df, x="GrLivArea", y="SalePrice", alpha=0.6, ax=ax)
    ax.set_title("Above-Grade Living Area (GrLivArea) vs SalePrice")
    ax.set_xlabel("GrLivArea (sq ft)")
    ax.set_ylabel("SalePrice (USD)")
    fig.tight_layout()
    p2 = figures_dir / "grlivarea_vs_saleprice.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Missing values bar chart
    if not missing_df.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        sns.barplot(data=missing_df, x="missing_pct", y="column", ax=ax, color="#c0392b")
        ax.set_title("Missing Values by Column (%)")
        ax.set_xlabel("Missing Percentage (%)")
        ax.set_ylabel("Feature")
        fig.tight_layout()
        p3 = figures_dir / "missing_values_pct.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3.name)

    # 4. Top correlated numerical features heatmap
    top_feats = ["SalePrice"] + corr_df.head(10)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        df[top_feats].corr(numeric_only=True),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        ax=ax,
    )
    ax.set_title("Top 10 Numerical Features Correlated with SalePrice")
    fig.tight_layout()
    p4 = figures_dir / "top_correlations_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    # 5. OverallQual vs SalePrice boxplot
    if "OverallQual" in df.columns:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        sns.boxplot(data=df, x="OverallQual", y="SalePrice", ax=ax)
        ax.set_title("SalePrice by Overall Quality (OverallQual)")
        ax.set_xlabel("OverallQual (1-10)")
        ax.set_ylabel("SalePrice (USD)")
        fig.tight_layout()
        p5 = figures_dir / "overallqual_vs_saleprice.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        saved.append(p5.name)

    return saved
