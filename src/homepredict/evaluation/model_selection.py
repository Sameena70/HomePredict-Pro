"""Phase 11 Model Selection, final held-out test evaluation, and reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline

from homepredict.evaluation.feature_experiments import LOG_CANDIDATE_COLS
from homepredict.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    PropertyFeatureEngineer,
)
from homepredict.features.transformation import LogFeatureTransformer
from homepredict.models.elastic_net import build_elastic_net_pipeline
from homepredict.models.lasso import build_lasso_pipeline
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    build_mlr_pipeline,
)
from homepredict.models.polynomial import build_polynomial_pipeline
from homepredict.models.ridge import build_ridge_pipeline
from homepredict.models.simple_regression import compute_regression_metrics


def select_and_evaluate_final_model(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    phase11_dir: Path,
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, object]:
    """Select best CV model, refit on all 1,168 train rows, evaluate once on 292 test rows."""
    best_model_name = str(summary_df.iloc[0]["model"])
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    eng_num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES
    inner_cv = KFold(n_splits=3, shuffle=True, random_state=random_state)

    best_params: dict[str, object] = {}
    if best_model_name == "MLR_Baseline":
        final_pipe = build_mlr_pipeline(SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES)
        final_pipe.fit(X_train, y_train)
    elif best_model_name == "MLR_Engineered_LogX":
        final_pipe = Pipeline(
            [
                ("eng", PropertyFeatureEngineer()),
                ("logx", LogFeatureTransformer(LOG_CANDIDATE_COLS)),
                ("mlr", build_mlr_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES)),
            ]
        )
        final_pipe.fit(X_train, y_train)
    elif best_model_name == "Ridge_Tuned":
        gs = GridSearchCV(
            build_ridge_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS),
            param_grid={"regressor__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X_train, y_train)
        final_pipe = gs.best_estimator_
        best_params = gs.best_params_
    elif best_model_name == "Lasso_Tuned":
        gs = GridSearchCV(
            build_lasso_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS),
            param_grid={"regressor__alpha": [10.0, 50.0, 100.0, 250.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X_train, y_train)
        final_pipe = gs.best_estimator_
        best_params = gs.best_params_
    elif best_model_name == "ElasticNet_Tuned":
        gs = GridSearchCV(
            build_elastic_net_pipeline(
                eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS
            ),
            param_grid={
                "regressor__alpha": [0.01, 0.1, 1.0],
                "regressor__l1_ratio": [0.2, 0.5, 0.8],
            },
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X_train, y_train)
        final_pipe = gs.best_estimator_
        best_params = gs.best_params_
    else:
        gs = GridSearchCV(
            build_polynomial_pipeline(
                eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS
            ),
            param_grid={"regressor__alpha": [1.0, 10.0, 50.0, 100.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X_train, y_train)
        final_pipe = gs.best_estimator_
        best_params = gs.best_params_

    y_test_pred = final_pipe.predict(X_test)
    test_metrics = compute_regression_metrics(y_test, y_test_pred)

    figures_dir = phase11_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. CV RMSE comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(data=summary_df, x="cv_rmse_mean", y="model", ax=ax, color="#2b5c8f")
    ax.set_title("Phase 11: Nested CV Mean RMSE Comparison (USD)")
    ax.set_xlabel("Mean CV RMSE (USD)")
    ax.set_ylabel("Model")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase11_cv_rmse_comparison.png", dpi=150)
    plt.close(fig)

    # 2. CV R2 comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(data=summary_df, x="cv_r2_mean", y="model", ax=ax, color="#27ae60")
    ax.set_xlim(0, 1.0)
    ax.set_title("Phase 11: Nested CV Mean R² Comparison")
    ax.set_xlabel("Mean CV R²")
    ax.set_ylabel("Model")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase11_cv_r2_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Actual vs Predicted (Final Selected Model on Test)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(y_test, y_test_pred, alpha=0.6, color="#2b5c8f")
    lims = [min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5)
    ax.set_title(f"{best_model_name} (Test Set): Actual vs Predicted SalePrice")
    ax.set_xlabel("Actual SalePrice (USD)")
    ax.set_ylabel("Predicted SalePrice (USD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase11_final_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 4. Residuals vs Predicted (Final Selected Model on Test)
    residuals = y_test.to_numpy() - y_test_pred
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(y_test_pred, residuals, alpha=0.6, color="#8e44ad")
    ax.axhline(0, color="#c0392b", linestyle="--", linewidth=1.5)
    ax.set_title(f"{best_model_name} (Test Set): Residuals vs Predicted")
    ax.set_xlabel("Predicted SalePrice (USD)")
    ax.set_ylabel("Residual (USD)")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase11_final_residuals.png", dpi=150)
    plt.close(fig)

    return {
        "selected_model": best_model_name,
        "best_params": best_params,
        "test_metrics": test_metrics,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
    }
