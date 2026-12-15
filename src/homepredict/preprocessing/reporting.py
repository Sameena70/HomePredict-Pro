"""Reporting utilities for Phase 5 data cleaning and preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_preprocessing_reports(
    metadata_path: Path,
    quality_json_path: Path,
    report_md_path: Path,
    metadata: dict[str, Any],
    quality_summary: dict[str, Any],
) -> None:
    """Write preprocessing metadata JSON, post-cleaning quality JSON, and Markdown report."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    quality_json_path.parent.mkdir(parents=True, exist_ok=True)
    report_md_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    quality_json_path.write_text(json.dumps(quality_summary, indent=2), encoding="utf-8")

    decisions = metadata["cleaning_decisions"]
    cat_none = ", ".join(decisions["structural_none_categorical"])
    num_zero = ", ".join(decisions["structural_zero_numerical"])
    num_imp = ", ".join(decisions["genuine_numerical_imputed"])
    cat_imp = ", ".join(decisions["genuine_categorical_imputed"])
    removed = ", ".join(decisions["removed_columns"])
    md = f"""# Data Cleaning & Preprocessing Report — HomePredict Pro

**Source:** `{metadata["source_dataset"]}`  
**Source SHA-256:** `{metadata["source_sha256"]}`  
**Status:** Phase 5 Complete (No Model Training Started)

---

## 1. Dimensions Summary
- **Input Shape:** {metadata["input_rows"]} rows × {metadata["input_columns"]} columns
- **Cleaned Dataset Shape:** {metadata["output_rows"]} rows × {metadata["output_columns"]} columns
- **Feature Matrix (`X_features.csv`):** {metadata["output_rows"]} rows
  × {metadata["feature_count"]} columns
- **Target Vector (`y_target.csv`):** {metadata["output_rows"]} rows (`{metadata["target_column"]}`)
- **Removed Columns:** `{removed}` (identifier excluded from predictors)

## 2. Missing-Value Handling
- **Structural Categorical Absence (`"None"`):** {cat_none}
- **Structural Numerical Absence (`0`):** {num_zero}
- **Genuine Numerical Imputation:** {num_imp}
- **Genuine Categorical Imputation:** {cat_imp}

## 3. Post-Cleaning Quality Verification
- **Remaining Missing Values:** {quality_summary["remaining_missing_values"]}
- **Duplicate Rows:** {quality_summary["duplicate_rows"]}
- **Infinite Values:** {quality_summary["infinite_values"]}
- **Target (`SalePrice`) Valid:** {quality_summary["target_valid"]}
"""
    report_md_path.write_text(md, encoding="utf-8")
