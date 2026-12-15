"""Leakage-free feature relevance and selection utilities."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def compute_feature_relevance(
    X_train: pd.DataFrame, y_train: pd.Series, numerical_cols: list[str]
) -> pd.DataFrame:
    """Compute Pearson correlation and Mutual Information on training data only."""
    X_num = X_train[numerical_cols].astype(float)
    mi_scores = mutual_info_regression(X_num, y_train, random_state=42)
    rows = []
    for col, mi in zip(numerical_cols, mi_scores, strict=True):
        corr = float(X_num[col].corr(y_train))
        rows.append(
            {
                "feature": col,
                "pearson_corr": round(corr, 4),
                "abs_corr": round(abs(corr), 4),
                "mutual_info": round(float(mi), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("mutual_info", ascending=False)


def build_selected_mlr_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    k_best: int | str = "all",
) -> Pipeline:
    """Build MLR pipeline with optional SelectKBest inside the training fold."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numerical_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("selector", SelectKBest(score_func=f_regression, k=k_best)),
            ("regressor", LinearRegression()),
        ]
    )
