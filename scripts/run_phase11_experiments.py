"""Entry point for Phase 11 Nested CV Model Experimentation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.evaluation.model_experiments import run_nested_cv_experiments


def main() -> int:
    """Run nested 5-fold outer / 3-fold inner CV experiments on training data only."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print("ERROR: Cleaned dataset not found.", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    fold_df, summary_df, hp_df = run_nested_cv_experiments(
        df, test_size=0.2, random_state=42, outer_splits=5, inner_splits=3
    )

    phase11_dir = project_root / "reports" / "phase11"
    phase11_dir.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(phase11_dir / "fold_level_results.csv", index=False)
    summary_df.to_csv(phase11_dir / "cross_validation_results.csv", index=False)
    summary_df.to_csv(phase11_dir / "model_comparison.csv", index=False)
    hp_df.to_csv(phase11_dir / "hyperparameter_results.csv", index=False)

    print("=== Phase 11 Nested CV Experiments Complete ===")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
