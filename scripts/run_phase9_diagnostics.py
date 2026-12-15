"""Entry point for Phase 9 Regression Diagnostics & Statistical Analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.evaluation.diagnostics import run_phase9_diagnostics


def main() -> int:
    """Run Phase 9 diagnostics on the training split and save reports."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "ames_housing_raw.csv"
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not raw_path.exists() or not cleaned_path.exists():
        print("ERROR: Raw or cleaned dataset missing.", file=sys.stderr)
        return 1

    df_raw = pd.read_csv(raw_path, usecols=["Id"])
    df_cleaned = pd.read_csv(cleaned_path, keep_default_na=False)

    phase9_dir = project_root / "reports" / "phase9"
    results = run_phase9_diagnostics(
        df_cleaned=df_cleaned,
        row_ids=df_raw["Id"],
        phase9_dir=phase9_dir,
        test_size=0.2,
        random_state=42,
    )

    print("=== Phase 9 Regression Diagnostics Complete ===")
    print("\nAssumption Tests:")
    print(results["assumption_tests"].to_string(index=False))
    print("\nTop 5 Numerical VIF:")
    print(results["vif_results"].head(5).to_string(index=False))
    print("\nSummary:")
    print(results["diagnostic_summary"].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
