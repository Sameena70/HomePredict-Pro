"""Lasso Regression pipeline builder for HomePredict Pro."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from homepredict.features.engineering import PropertyFeatureEngineer
from homepredict.features.transformation import LogFeatureTransformer


def build_lasso_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    log_cols: list[str] | None = None,
    alpha: float = 100.0,
    max_iter: int = 10000,
) -> Pipeline:
    """Build a leakage-free Lasso Regression pipeline."""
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
    steps: list[tuple[str, object]] = [("eng", PropertyFeatureEngineer())]
    if log_cols:
        steps.append(("logx", LogFeatureTransformer(log_cols)))
    steps.extend(
        [
            ("preprocessor", preprocessor),
            ("regressor", Lasso(alpha=alpha, max_iter=max_iter, random_state=42)),
        ]
    )
    return Pipeline(steps=steps)
