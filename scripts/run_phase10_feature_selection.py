"""Entry point for Phase 10 Feature Selection & CV Experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from homepredict.evaluation.feature_experiments import (
    generate_phase10_figures,
    run_feature_experiments_cv,
)
from homepredict.features.engineering import ENGINEERED_NUMERICAL_FEATURES, PropertyFeatureEngineer
from homepredict.features.selection import compute_feature_relevance
from homepredict.models.multiple_regression import SELECTED_NUMERICAL_FEATURES


def main() -> int:
    """Run Phase 10 feature relevance, selection, and 5-fold CV experiments."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print("ERROR: Cleaned dataset not found.", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    phase10_dir = project_root / "reports" / "phase10"
    phase10_dir.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = train_test_split(
        df.drop(columns=["SalePrice"]), df["SalePrice"], test_size=0.2, random_state=42
    )
    X_train_eng = PropertyFeatureEngineer().fit_transform(X_train)
    eng_num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES
    relevance_df = compute_feature_relevance(X_train_eng, y_train, eng_num_cols)
    relevance_df.to_csv(phase10_dir / "feature_importance_or_relevance.csv", index=False)

    fold_df, summary_df = run_feature_experiments_cv(df, test_size=0.2, random_state=42, n_splits=5)
    fold_df.to_csv(phase10_dir / "feature_selection_results.csv", index=False)
    summary_df.to_csv(phase10_dir / "cross_validation_comparison.csv", index=False)
    summary_df.to_csv(phase10_dir / "experiment_summary.csv", index=False)

    figures = generate_phase10_figures(
        X_train_eng, relevance_df, summary_df, phase10_dir / "figures"
    )

    best = summary_df.iloc[0]
    md = f"""# Feature Selection & Experimentation Report — HomePredict Pro

**Best CV Candidate:** `{best["candidate"]}`  
**5-Fold CV Mean RMSE:** ${best["cv_rmse_mean"]:,.2f} ± ${best["cv_rmse_std"]:,.2f}  
**Mean R²:** {best["cv_r2_mean"]:.4f} ± {best["cv_r2_std"]:.4f}

## Cross-Validation Comparison
{summary_df.to_string(index=False)}

## Generated Figures (`reports/phase10/figures/`)
{", ".join(figures)}
"""
    (phase10_dir / "FEATURE_SELECTION_REPORT.md").write_text(md, encoding="utf-8")

    print("=== Phase 10 Feature Selection & CV Complete ===")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
