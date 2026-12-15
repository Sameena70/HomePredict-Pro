"""Correlation and multicollinearity exploration."""

from __future__ import annotations

import pandas as pd


def compute_target_correlations(df: pd.DataFrame, target_col: str = "SalePrice") -> pd.DataFrame:
    """Compute Pearson correlations of numerical features with the target."""
    num_df = df.select_dtypes(include="number").drop(columns=["Id"], errors="ignore")
    corr = num_df.corr(numeric_only=True)[target_col].drop(target_col).sort_values(ascending=False)
    return corr.reset_index().rename(columns={"index": "feature", target_col: "correlation"})


def find_high_collinearity_pairs(
    df: pd.DataFrame, target_col: str = "SalePrice", threshold: float = 0.75
) -> pd.DataFrame:
    """Identify pairs of numerical predictors with |r| >= threshold."""
    num_df = df.select_dtypes(include="number").drop(columns=["Id", target_col], errors="ignore")
    corr_mat = num_df.corr(numeric_only=True)
    pairs = []
    cols = corr_mat.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_mat.iloc[i, j])
            if abs(val) >= threshold:
                pairs.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "correlation": round(val, 4),
                    }
                )
    return (
        pd.DataFrame(pairs).sort_values(by="correlation", ascending=False)
        if pairs
        else pd.DataFrame()
    )
