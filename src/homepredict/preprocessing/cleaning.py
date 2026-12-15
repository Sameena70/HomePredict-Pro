"""Data cleaning and feature/target separation for Ames Housing."""

from __future__ import annotations

from typing import Any

import pandas as pd

STRUCTURAL_NONE_CAT_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]

STRUCTURAL_ZERO_NUM_COLS = [
    "GarageYrBlt",
    "MasVnrArea",
]


def clean_ames_dataset(
    df: pd.DataFrame, target_col: str = "SalePrice", id_col: str = "Id"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, dict[str, Any]]:
    """Clean raw Ames dataset and separate features X and target y.

    Returns:
        cleaned_df: Full cleaned DataFrame (excluding id_col).
        X: Predictive features DataFrame (excluding id_col and target_col).
        y: Target Series (SalePrice).
        decisions: Dictionary documenting cleaning decisions.
    """
    cleaned = df.copy()

    cat_filled = []
    for col in STRUCTURAL_NONE_CAT_COLS:
        if col in cleaned.columns and cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna("None")
            cat_filled.append(col)

    num_zero_filled = []
    for col in STRUCTURAL_ZERO_NUM_COLS:
        if col in cleaned.columns and cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(0)
            num_zero_filled.append(col)

    genuine_num_filled = []
    if "LotFrontage" in cleaned.columns and cleaned["LotFrontage"].isna().any():
        cleaned["LotFrontage"] = cleaned["LotFrontage"].fillna(cleaned["LotFrontage"].median())
        genuine_num_filled.append("LotFrontage (median)")

    genuine_cat_filled = []
    if "Electrical" in cleaned.columns and cleaned["Electrical"].isna().any():
        mode_val = cleaned["Electrical"].mode(dropna=True).iloc[0]
        cleaned["Electrical"] = cleaned["Electrical"].fillna(mode_val)
        genuine_cat_filled.append(f"Electrical (mode={mode_val})")

    removed_cols = []
    if id_col in cleaned.columns:
        cleaned = cleaned.drop(columns=[id_col])
        removed_cols.append(id_col)

    y = cleaned[target_col].copy()
    X = cleaned.drop(columns=[target_col]).copy()

    decisions = {
        "structural_none_categorical": cat_filled,
        "structural_zero_numerical": num_zero_filled,
        "genuine_numerical_imputed": genuine_num_filled,
        "genuine_categorical_imputed": genuine_cat_filled,
        "removed_columns": removed_cols,
        "outliers_removed": 0,
    }
    return cleaned, X, y, decisions
