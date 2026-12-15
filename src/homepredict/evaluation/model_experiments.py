"""Nested Cross-Validation experimentation for Phase 11."""

from __future__ import annotations

import pandas as pd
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


def run_nested_cv_experiments(
    df: pd.DataFrame,
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
    outer_splits: int = 5,
    inner_splits: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run nested CV (5-fold outer, 3-fold inner) on the 80% training split only."""
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    X_train, _, y_train, _ = train_test_split(X, y, test_size=test_size, random_state=random_state)

    outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=random_state)
    inner_cv = KFold(n_splits=inner_splits, shuffle=True, random_state=random_state)

    eng_num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES

    fold_rows = []
    hp_rows = []

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_cv.split(X_train), start=1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        # 1. Phase 7 MLR Baseline
        mlr_base = build_mlr_pipeline(SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES)
        mlr_base.fit(X_tr, y_tr)
        m_base = compute_regression_metrics(y_val, mlr_base.predict(X_val))
        fold_rows.append({"model": "MLR_Baseline", "fold": fold_idx, **m_base})

        # 2. Phase 10 MLR_Engineered_LogX
        mlr_eng = Pipeline(
            [
                ("eng", PropertyFeatureEngineer()),
                ("logx", LogFeatureTransformer(LOG_CANDIDATE_COLS)),
                ("mlr", build_mlr_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES)),
            ]
        )
        mlr_eng.fit(X_tr, y_tr)
        m_eng = compute_regression_metrics(y_val, mlr_eng.predict(X_val))
        fold_rows.append({"model": "MLR_Engineered_LogX", "fold": fold_idx, **m_eng})

        # 3. Tuned Ridge
        ridge_gs = GridSearchCV(
            build_ridge_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS),
            param_grid={"regressor__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        ridge_gs.fit(X_tr, y_tr)
        m_ridge = compute_regression_metrics(y_val, ridge_gs.predict(X_val))
        fold_rows.append({"model": "Ridge_Tuned", "fold": fold_idx, **m_ridge})
        hp_rows.append(
            {"model": "Ridge_Tuned", "fold": fold_idx, "best_params": str(ridge_gs.best_params_)}
        )

        # 4. Tuned Lasso
        lasso_gs = GridSearchCV(
            build_lasso_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS),
            param_grid={"regressor__alpha": [10.0, 50.0, 100.0, 250.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        lasso_gs.fit(X_tr, y_tr)
        m_lasso = compute_regression_metrics(y_val, lasso_gs.predict(X_val))
        fold_rows.append({"model": "Lasso_Tuned", "fold": fold_idx, **m_lasso})
        hp_rows.append(
            {"model": "Lasso_Tuned", "fold": fold_idx, "best_params": str(lasso_gs.best_params_)}
        )

        # 5. Tuned ElasticNet
        enet_gs = GridSearchCV(
            build_elastic_net_pipeline(
                eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS
            ),
            param_grid={
                "regressor__alpha": [0.01, 0.1, 1.0],
                "regressor__l1_ratio": [0.2, 0.5, 0.8],
            },
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        enet_gs.fit(X_tr, y_tr)
        m_enet = compute_regression_metrics(y_val, enet_gs.predict(X_val))
        fold_rows.append({"model": "ElasticNet_Tuned", "fold": fold_idx, **m_enet})
        hp_rows.append(
            {
                "model": "ElasticNet_Tuned",
                "fold": fold_idx,
                "best_params": str(enet_gs.best_params_),
            }
        )

        # 6. Tuned Polynomial (degree=2 on key numericals + Ridge)
        poly_gs = GridSearchCV(
            build_polynomial_pipeline(
                eng_num_cols, SELECTED_CATEGORICAL_FEATURES, LOG_CANDIDATE_COLS
            ),
            param_grid={"regressor__alpha": [1.0, 10.0, 50.0, 100.0]},
            cv=inner_cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        poly_gs.fit(X_tr, y_tr)
        m_poly = compute_regression_metrics(y_val, poly_gs.predict(X_val))
        fold_rows.append({"model": "Polynomial_Deg2_Ridge", "fold": fold_idx, **m_poly})
        hp_rows.append(
            {
                "model": "Polynomial_Deg2_Ridge",
                "fold": fold_idx,
                "best_params": str(poly_gs.best_params_),
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    hp_df = pd.DataFrame(hp_rows)

    summary_rows = []
    for name in fold_df["model"].unique():
        sub = fold_df[fold_df["model"] == name]
        summary_rows.append(
            {
                "model": name,
                "cv_mae_mean": round(float(sub["mae"].mean()), 2),
                "cv_mae_std": round(float(sub["mae"].std(ddof=1)), 2),
                "cv_rmse_mean": round(float(sub["rmse"].mean()), 2),
                "cv_rmse_std": round(float(sub["rmse"].std(ddof=1)), 2),
                "cv_r2_mean": round(float(sub["r2"].mean()), 4),
                "cv_r2_std": round(float(sub["r2"].std(ddof=1)), 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("cv_rmse_mean")
    return fold_df, summary_df, hp_df
