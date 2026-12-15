"""Univariate statistical summaries for numerical and categorical features."""

from __future__ import annotations

import pandas as pd


def summarize_numerical(df: pd.DataFrame) -> pd.DataFrame:
    """Compute univariate statistics for all numerical columns."""
    num_df = df.select_dtypes(include="number")
    rows = []
    for col in num_df.columns:
        s = num_df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        rows.append(
            {
                "column": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurtosis()), 4),
            }
        )
    return pd.DataFrame(rows)


def summarize_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Compute univariate summaries for all categorical columns."""
    cat_df = df.select_dtypes(exclude="number")
    rows = []
    for col in cat_df.columns:
        s = cat_df[col]
        vc = s.value_counts(dropna=True)
        top_cat = str(vc.index[0]) if len(vc) > 0 else "N/A"
        top_cnt = int(vc.iloc[0]) if len(vc) > 0 else 0
        rare_cnt = int((vc < 0.01 * len(df)).sum())
        rows.append(
            {
                "column": col,
                "unique_count": int(s.nunique(dropna=True)),
                "missing_count": int(s.isna().sum()),
                "top_category": top_cat,
                "top_frequency": top_cnt,
                "rare_categories_lt_1pct": rare_cnt,
            }
        )
    return pd.DataFrame(rows)
