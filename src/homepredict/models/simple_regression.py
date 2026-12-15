"""Simple Linear Regression modeling, evaluation, and interpretation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


@dataclass
class SimpleRegressionResult:
    """Container for Simple Linear Regression artifacts and metrics."""

    model: LinearRegression
    predictor: str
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
    interpretation: dict[str, Any]


def validate_single_predictor_data(
    df: pd.DataFrame, predictor: str = "GrLivArea", target: str = "SalePrice"
) -> None:
    """Validate predictor and target columns before Simple Linear Regression."""
    for col in (predictor, target):
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found.")
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values.")
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' must be numeric.")
    if (df[target] <= 0).any():
        raise ValueError(f"Target column '{target}' must be strictly positive.")


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def train_simple_linear_regression(
    df: pd.DataFrame,
    predictor: str = "GrLivArea",
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
) -> SimpleRegressionResult:
    """Train and evaluate a Simple Linear Regression model."""
    validate_single_predictor_data(df, predictor=predictor, target=target)

    X = df[[predictor]].copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    intercept = float(model.intercept_)
    coef = float(model.coef_[0])
    equation = f"{target} = {intercept:.2f} + {coef:.2f} * {predictor}"

    interpretation = {
        "predictor": predictor,
        "target": target,
        "intercept": round(intercept, 4),
        "coefficient": round(coef, 4),
        "equation": equation,
        "unit_change_meaning": (
            f"Each additional square foot of {predictor} is associated with an estimated "
            f"change of ${coef:,.2f} in {target}, holding no other variables constant."
        ),
        "intercept_meaning": (
            f"The intercept (${intercept:,.2f}) is the theoretical predicted {target} when "
            f"{predictor} = 0 sq ft; it has no direct physical meaning because 0 sq ft homes "
            "do not exist in the observed data."
        ),
        "extrapolation_warning": (
            f"Predictions outside the observed {predictor} range "
            f"({int(X[predictor].min())}–{int(X[predictor].max())} sq ft) are extrapolations "
            "and may be unreliable. Association does not imply causation."
        ),
    }

    return SimpleRegressionResult(
        model=model,
        predictor=predictor,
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
        interpretation=interpretation,
    )
