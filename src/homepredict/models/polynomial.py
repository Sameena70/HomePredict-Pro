"""Controlled Polynomial Regression pipeline builder for HomePredict Pro."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from homepredict.features.engineering import PropertyFeatureEngineer
from homepredict.features.transformation import LogFeatureTransformer

POLY_NUM_SUBSET = ["GrLivArea", "TotalBsmtSF", "OverallQual"]


def build_polynomial_pipeline(
    numerical_cols: list[str],
    categorical_cols: list[str],
    log_cols: list[str] | None = None,
    degree: int = 2,
    alpha: float = 10.0,
) -> Pipeline:
    """Build a controlled degree-2 polynomial pipeline on key numerical features."""
    other_num_cols = [c for c in numerical_cols if c not in POLY_NUM_SUBSET]

    poly_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )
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
            ("poly_num", poly_pipe, POLY_NUM_SUBSET),
            ("num", num_pipe, other_num_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
    )
    steps: list[tuple[str, object]] = [("eng", PropertyFeatureEngineer())]
    if log_cols:
        steps.append(("logx", LogFeatureTransformer(log_cols)))
    steps.extend([("preprocessor", preprocessor), ("regressor", Ridge(alpha=alpha))])
    return Pipeline(steps=steps)
