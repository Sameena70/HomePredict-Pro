"""Missing-value pattern analysis."""

from __future__ import annotations

import pandas as pd


def analyze_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing-value counts and percentages for columns with missingness."""
    miss_count = df.isna().sum()
    miss_count = miss_count[miss_count > 0].sort_values(ascending=False)
    rows = []
    n = len(df)
    for col, cnt in miss_count.items():
        rows.append(
            {
                "column": col,
                "missing_count": int(cnt),
                "missing_pct": round(float(cnt / n * 100), 2),
                "dtype": str(df[col].dtype),
            }
        )
    return pd.DataFrame(rows)
