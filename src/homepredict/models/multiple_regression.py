"""Multiple Linear Regression modeling, pipeline construction, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from homepredict.models.simple_regression import compute_regression_metrics

SELECTED_NUMERICAL_FEATURES = [
    "GrLivArea",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "TotRmsAbvGrd",
]

SELECTED_CATEGORICAL_FEATURES = [
    "Neighborhood",
    "HouseStyle",
    "KitchenQual",
    "ExterQual",
    "Foundation",
    "MSZoning",
]


@dataclass
class MultipleRegressionResult:
    """Container for Multiple Linear Regression pipeline, predictions, and metrics."""

    pipeline: Pipeline
    numerical_features: list[str]
    categorical_features: list[str]
    target: str
    test_size: float
    random_state: int
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_train_pred: np.ndarray
    y_test_pred: np.ndarray
    train_metrics: dict[str, float]
    test_metrics: dict[str, float]
    feature_names_out: list[str]
    coefficients: list[dict[str, Any]]
    intercept: float


def build_mlr_pipeline(numerical_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Build a leakage-free Pipeline with ColumnTransformer and LinearRegression."""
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
            ("num", num_pipe, numerical_features),
            ("cat", cat_pipe, categorical_features),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def train_multiple_linear_regression(
    df: pd.DataFrame,
    numerical_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
) -> MultipleRegressionResult:
    """Train and evaluate a Multiple Linear Regression pipeline."""
    num_cols = numerical_features or SELECTED_NUMERICAL_FEATURES
    cat_cols = categorical_features or SELECTED_CATEGORICAL_FEATURES
    all_features = num_cols + cat_cols

    missing_cols = [c for c in all_features + [target] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    X = df[all_features].copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_mlr_pipeline(num_cols, cat_cols)
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names_out = list(preprocessor.get_feature_names_out())
    coefs = [
        {"feature": name, "coefficient": round(float(val), 4)}
        for name, val in zip(feature_names_out, regressor.coef_, strict=True)
    ]

    return MultipleRegressionResult(
        pipeline=pipeline,
        numerical_features=num_cols,
        categorical_features=cat_cols,
        target=target,
        test_size=test_size,
        random_state=random_state,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_train_pred=y_train_pred,
        y_test_pred=y_test_pred,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        feature_names_out=feature_names_out,
        coefficients=coefs,
        intercept=round(float(regressor.intercept_), 4),
    )
