"""Phase 10 Feature Engineering & Selection 5-Fold CV experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline

from homepredict.features.engineering import (
    ENGINEERED_NUMERICAL_FEATURES,
    PropertyFeatureEngineer,
)
from homepredict.features.selection import build_selected_mlr_pipeline
from homepredict.features.transformation import (
    LogFeatureTransformer,
    build_log_target_regressor,
)
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    build_mlr_pipeline,
)
from homepredict.models.simple_regression import compute_regression_metrics

LOG_CANDIDATE_COLS = ["GrLivArea", "LotArea", "TotalBsmtSF", "TotalLivingAndBsmtSF"]


def run_feature_experiments_cv(
    df: pd.DataFrame,
    target: str = "SalePrice",
    test_size: float = 0.2,
    random_state: int = 42,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 5-fold CV on training data only across baseline and engineered candidates."""
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    X_train, _, y_train, _ = train_test_split(X, y, test_size=test_size, random_state=random_state)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    eng_num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES

    fold_rows = []
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train), start=1):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]

        candidates = {
            "SLR_Baseline": Pipeline([("reg", LinearRegression())]),
            "MLR_Baseline": build_mlr_pipeline(
                SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES
            ),
            "MLR_Engineered": Pipeline(
                [
                    ("eng", PropertyFeatureEngineer()),
                    ("mlr", build_mlr_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES)),
                ]
            ),
            "MLR_Engineered_LogX": Pipeline(
                [
                    ("eng", PropertyFeatureEngineer()),
                    ("logx", LogFeatureTransformer(LOG_CANDIDATE_COLS)),
                    ("mlr", build_mlr_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES)),
                ]
            ),
            "MLR_Engineered_LogY": build_log_target_regressor(
                Pipeline(
                    [
                        ("eng", PropertyFeatureEngineer()),
                        ("mlr", build_mlr_pipeline(eng_num_cols, SELECTED_CATEGORICAL_FEATURES)),
                    ]
                )
            ),
            "MLR_Selected_K35": Pipeline(
                [
                    ("eng", PropertyFeatureEngineer()),
                    (
                        "mlr",
                        build_selected_mlr_pipeline(
                            eng_num_cols, SELECTED_CATEGORICAL_FEATURES, k_best=35
                        ),
                    ),
                ]
            ),
        }

        for name, model in candidates.items():
            if name == "SLR_Baseline":
                model.fit(X_tr[["GrLivArea"]], y_tr)
                preds = model.predict(X_val[["GrLivArea"]])
            else:
                model.fit(X_tr, y_tr)
                preds = model.predict(X_val)
            m = compute_regression_metrics(y_val, preds)
            fold_rows.append({"candidate": name, "fold": fold_idx, **m})

    fold_df = pd.DataFrame(fold_rows)
    summary_rows = []
    for name in fold_df["candidate"].unique():
        sub = fold_df[fold_df["candidate"] == name]
        summary_rows.append(
            {
                "candidate": name,
                "cv_mae_mean": round(float(sub["mae"].mean()), 2),
                "cv_mae_std": round(float(sub["mae"].std(ddof=1)), 2),
                "cv_rmse_mean": round(float(sub["rmse"].mean()), 2),
                "cv_rmse_std": round(float(sub["rmse"].std(ddof=1)), 2),
                "cv_r2_mean": round(float(sub["r2"].mean()), 4),
                "cv_r2_std": round(float(sub["r2"].std(ddof=1)), 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("cv_rmse_mean")
    return fold_df, summary_df


def generate_phase10_figures(
    X_train_eng: pd.DataFrame,
    relevance_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Generate Phase 10 feature engineering and CV comparison figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    saved: list[str] = []

    # 1. CV R2 comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(data=summary_df, x="cv_r2_mean", y="candidate", ax=ax, color="#2b5c8f")
    ax.set_xlim(0, 1.0)
    ax.set_title("Phase 10: 5-Fold CV Mean R² Comparison")
    ax.set_xlabel("Mean CV R²")
    ax.set_ylabel("Candidate")
    fig.tight_layout()
    p1 = figures_dir / "phase10_cv_r2_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. CV RMSE comparison
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.barplot(data=summary_df, x="cv_rmse_mean", y="candidate", ax=ax, color="#c0392b")
    ax.set_title("Phase 10: 5-Fold CV Mean RMSE Comparison (USD)")
    ax.set_xlabel("Mean CV RMSE (USD)")
    ax.set_ylabel("Candidate")
    fig.tight_layout()
    p2 = figures_dir / "phase10_cv_rmse_comparison.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Feature relevance (Mutual Information)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.barplot(data=relevance_df.head(12), x="mutual_info", y="feature", ax=ax, color="#27ae60")
    ax.set_title("Top 12 Numerical Features by Mutual Information (Train Only)")
    ax.set_xlabel("Mutual Information Score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    p3 = figures_dir / "phase10_feature_relevance.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Engineered features correlation heatmap
    eng_cols = ["TotalLivingAndBsmtSF", "HouseAgeAtSale", "YearsSinceRemod", "TotalBathrooms"]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(X_train_eng[eng_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Engineered Numerical Features Correlation Heatmap")
    fig.tight_layout()
    p4 = figures_dir / "phase10_engineered_corr_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4.name)

    return saved
