"""Dataset validation utilities prior to cleaning and preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_raw_dataframe(
    df: pd.DataFrame, target_col: str = "SalePrice", id_col: str = "Id"
) -> None:
    """Validate raw Ames Housing DataFrame structure and target integrity."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing.")
    if id_col not in df.columns:
        raise ValueError(f"Identifier column '{id_col}' is missing.")
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")
    if df[target_col].isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values.")
    if (df[target_col] <= 0).any():
        raise ValueError(f"Target column '{target_col}' contains non-positive values.")

    num_df = df.select_dtypes(include="number")
    if np.isinf(num_df.to_numpy()).any():
        raise ValueError("Infinite values detected in numerical columns.")
