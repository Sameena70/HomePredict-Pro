"""5-Fold Cross-Validation for SLR and MLR on training data only."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split

from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    build_mlr_pipeline,
)
from homepredict.models.simple_regression import compute_regression_metrics


@dataclass
class CrossValidationResult:
    """Container for 5-fold cross-validation results."""

    n_splits: int
    random_state: int
    train_rows: int
    test_rows: int
    fold_scores: pd.DataFrame
    summary_metrics: pd.DataFrame


def run_five_fold_cv(
    df: pd.DataFrame,
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
    n_splits: int = 5,
) -> CrossValidationResult:
    """Run identical 5-fold CV for SLR and MLR on the 80% training split only."""
    all_mlr_cols = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    X_all = df[all_mlr_cols].copy()
    y_all = df[target].copy()

    X_train, X_test, y_train, _ = train_test_split(
        X_all, y_all, test_size=test_size, random_state=random_state
    )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_rows = []

    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train), start=1):
        X_tr_fold = X_train.iloc[tr_idx]
        X_val_fold = X_train.iloc[val_idx]
        y_tr_fold = y_train.iloc[tr_idx]
        y_val_fold = y_train.iloc[val_idx]

        # Model A: Simple Linear Regression (GrLivArea only)
        slr = LinearRegression()
        slr.fit(X_tr_fold[["GrLivArea"]], y_tr_fold)
        slr_pred = slr.predict(X_val_fold[["GrLivArea"]])
        slr_m = compute_regression_metrics(y_val_fold, slr_pred)
        fold_rows.append({"model": "SLR", "fold": fold_idx, **slr_m})

        # Model B: Multiple Linear Regression (Pipeline fitted per fold)
        mlr = build_mlr_pipeline(SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES)
        mlr.fit(X_tr_fold, y_tr_fold)
        mlr_pred = mlr.predict(X_val_fold)
        mlr_m = compute_regression_metrics(y_val_fold, mlr_pred)
        fold_rows.append({"model": "MLR", "fold": fold_idx, **mlr_m})

    fold_df = pd.DataFrame(fold_rows)

    summary_rows = []
    for model_name in ["SLR", "MLR"]:
        sub = fold_df[fold_df["model"] == model_name]
        for metric in ["mae", "mse", "rmse", "r2"]:
            summary_rows.append(
                {
                    "model": model_name,
                    "metric": metric,
                    "mean": round(float(sub[metric].mean()), 4),
                    "std": round(float(sub[metric].std(ddof=1)), 4),
                }
            )
    summary_df = pd.DataFrame(summary_rows)

    return CrossValidationResult(
        n_splits=n_splits,
        random_state=random_state,
        train_rows=len(X_train),
        test_rows=len(X_test),
        fold_scores=fold_df,
        summary_metrics=summary_df,
    )
