"""Main entry point for Phase 5 data cleaning and preprocessing."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from homepredict.preprocessing.cleaning import clean_ames_dataset
from homepredict.preprocessing.reporting import write_preprocessing_reports
from homepredict.preprocessing.validation import validate_raw_dataframe


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main() -> int:
    """Run data cleaning, separation, and metadata/report generation."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "ames_housing_raw.csv"
    if not raw_path.exists():
        print(f"ERROR: Raw dataset not found at {raw_path}", file=sys.stderr)
        return 1

    df_raw = pd.read_csv(raw_path)
    validate_raw_dataframe(df_raw, target_col="SalePrice", id_col="Id")

    cleaned_df, X, y, decisions = clean_ames_dataset(df_raw, target_col="SalePrice", id_col="Id")

    processed_dir = project_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = processed_dir / "cleaned_dataset.csv"
    x_path = processed_dir / "X_features.csv"
    y_path = processed_dir / "y_target.csv"

    cleaned_df.to_csv(cleaned_path, index=False)
    X.to_csv(x_path, index=False)
    y.to_frame(name="SalePrice").to_csv(y_path, index=False)

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    metadata = {
        "source_dataset": "data/raw/ames_housing_raw.csv",
        "source_sha256": compute_sha256(raw_path),
        "input_rows": int(df_raw.shape[0]),
        "input_columns": int(df_raw.shape[1]),
        "output_rows": int(cleaned_df.shape[0]),
        "output_columns": int(cleaned_df.shape[1]),
        "feature_count": int(X.shape[1]),
        "numerical_feature_count": len(num_cols),
        "categorical_feature_count": len(cat_cols),
        "target_column": "SalePrice",
        "identifier_column": "Id",
        "cleaning_decisions": decisions,
        "output_checksums": {
            "cleaned_dataset.csv": compute_sha256(cleaned_path),
            "X_features.csv": compute_sha256(x_path),
            "y_target.csv": compute_sha256(y_path),
        },
    }

    quality_summary = {
        "rows": int(cleaned_df.shape[0]),
        "columns": int(cleaned_df.shape[1]),
        "feature_count": int(X.shape[1]),
        "remaining_missing_values": int(cleaned_df.isna().sum().sum()),
        "duplicate_rows": int(cleaned_df.duplicated().sum()),
        "infinite_values": int(
            np.isinf(cleaned_df.select_dtypes(include="number").to_numpy()).sum()
        ),
        "target_valid": bool((y > 0).all() and not y.isna().any()),
        "id_in_features": "Id" in X.columns,
        "target_in_features": "SalePrice" in X.columns,
    }

    write_preprocessing_reports(
        metadata_path=processed_dir / "preprocessing_metadata.json",
        quality_json_path=project_root
        / "reports"
        / "preprocessing"
        / "DATA_QUALITY_AFTER_CLEANING.json",
        report_md_path=project_root / "reports" / "preprocessing" / "DATA_CLEANING_REPORT.md",
        metadata=metadata,
        quality_summary=quality_summary,
    )

    print("Preprocessing complete. Outputs written to data/processed/ and reports/preprocessing/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
