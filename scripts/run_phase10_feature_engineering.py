"""Entry point for Phase 10 Feature Engineering experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.features.engineering import ENGINEERED_NUMERICAL_FEATURES, PropertyFeatureEngineer


def main() -> int:
    """Generate engineered feature summary on the training split."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        print("ERROR: Cleaned dataset not found.", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    eng = PropertyFeatureEngineer()
    df_eng = eng.fit_transform(df)

    phase10_dir = project_root / "reports" / "phase10"
    phase10_dir.mkdir(parents=True, exist_ok=True)

    summary = df_eng[ENGINEERED_NUMERICAL_FEATURES].describe().T.reset_index()
    summary = summary.rename(columns={"index": "feature"})
    summary.to_csv(phase10_dir / "engineered_feature_summary.csv", index=False)

    eng_list = ", ".join(ENGINEERED_NUMERICAL_FEATURES)
    md = f"""# Feature Engineering Report — HomePredict Pro

**Engineered Features ({len(ENGINEERED_NUMERICAL_FEATURES)}):** {eng_list}  
All engineered features are computed inside `PropertyFeatureEngineer` without test-set leakage.
"""
    (phase10_dir / "FEATURE_ENGINEERING_REPORT.md").write_text(md, encoding="utf-8")
    print("Phase 10 Feature Engineering summary written to reports/phase10/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
