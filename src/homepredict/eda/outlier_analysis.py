"""IQR-based outlier exploration for key numerical features and target."""

from __future__ import annotations

import pandas as pd


def detect_iqr_outliers(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute IQR-based outlier counts and bounds for specified columns."""
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "outlier_count": outliers,
                "outlier_pct": round(outliers / len(s) * 100, 2),
            }
        )
    return pd.DataFrame(rows)
