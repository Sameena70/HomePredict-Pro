"""Bivariate relationship analysis with SalePrice."""

from __future__ import annotations

import pandas as pd

KEY_NUMERICAL_FEATURES = [
    "GrLivArea",
    "OverallQual",
    "GarageCars",
    "TotalBsmtSF",
    "1stFlrSF",
    "YearBuilt",
    "FullBath",
]

KEY_CATEGORICAL_FEATURES = [
    "Neighborhood",
    "HouseStyle",
    "ExterQual",
    "KitchenQual",
    "GarageType",
]


def analyze_categorical_target(df: pd.DataFrame, target_col: str = "SalePrice") -> pd.DataFrame:
    """Compute grouped SalePrice statistics for key categorical features."""
    rows = []
    for col in KEY_CATEGORICAL_FEATURES:
        if col not in df.columns:
            continue
        grouped = (
            df.groupby(col, dropna=False)[target_col]
            .agg(["count", "mean", "median", "std"])
            .reset_index()
        )
        grouped.insert(0, "feature", col)
        grouped = grouped.rename(columns={col: "category"})
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
