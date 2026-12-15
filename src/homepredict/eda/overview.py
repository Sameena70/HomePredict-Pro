"""Dataset overview analysis for Ames Housing."""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_overview(df: pd.DataFrame, target_col: str = "SalePrice") -> dict[str, Any]:
    """Compute structural overview statistics for the dataset."""
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    near_constant = []
    for col in df.columns:
        top_freq = df[col].value_counts(normalize=True, dropna=False).iloc[0]
        if top_freq >= 0.95:
            near_constant.append({"column": col, "top_proportion": round(float(top_freq), 4)})

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_count": len(num_cols),
        "categorical_count": len(cat_cols),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "identifier_columns": [c for c in ["Id", "Order", "PID"] if c in df.columns],
        "near_constant_columns": near_constant,
        "target_column": target_col,
    }
