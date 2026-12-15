"""Independent verification script for Phase 5 preprocessed outputs."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_RAW_SHA256 = "25273b2e062575f43bad23211f4f9d0df28502c95cd8cc84a4172bfe552b6e93"


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_preprocessing(project_root: Path) -> int:
    """Verify preprocessed datasets, checksums, alignment, and quality."""
    raw_path = project_root / "data" / "raw" / "ames_housing_raw.csv"
    processed_dir = project_root / "data" / "processed"
    cleaned_path = processed_dir / "cleaned_dataset.csv"
    x_path = processed_dir / "X_features.csv"
    y_path = processed_dir / "y_target.csv"
    meta_path = processed_dir / "preprocessing_metadata.json"

    for p in [raw_path, cleaned_path, x_path, y_path, meta_path]:
        if not p.exists():
            print(f"ERROR: Required file missing: {p}", file=sys.stderr)
            return 1

    if compute_sha256(raw_path) != EXPECTED_RAW_SHA256:
        print("ERROR: Raw dataset SHA-256 checksum changed!", file=sys.stderr)
        return 1

    cleaned = pd.read_csv(cleaned_path, keep_default_na=False)
    X = pd.read_csv(x_path, keep_default_na=False)
    y = pd.read_csv(y_path, keep_default_na=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if len(cleaned) != 1460 or len(X) != 1460 or len(y) != 1460:
        print("ERROR: Row count mismatch; expected 1460 rows.", file=sys.stderr)
        return 1
    if cleaned.isna().sum().sum() != 0:
        print("ERROR: Missing values remain in cleaned_dataset.csv.", file=sys.stderr)
        return 1
    if np.isinf(X.select_dtypes(include="number").to_numpy()).any():
        print("ERROR: Infinite values detected in X_features.csv.", file=sys.stderr)
        return 1
    if "Id" in X.columns or "SalePrice" in X.columns:
        print("ERROR: 'Id' or 'SalePrice' leaked into X_features.csv.", file=sys.stderr)
        return 1
    if y["SalePrice"].isna().any() or (y["SalePrice"] <= 0).any():
        print("ERROR: Invalid values in y_target.csv.", file=sys.stderr)
        return 1
    if meta["output_checksums"]["X_features.csv"] != compute_sha256(x_path):
        print("ERROR: X_features.csv checksum mismatch with metadata.", file=sys.stderr)
        return 1

    print("=== HomePredict Pro — Preprocessing Verification ===")
    print(f"Raw SHA-256:       {EXPECTED_RAW_SHA256} (UNCHANGED)")
    print(f"Cleaned shape:     {cleaned.shape[0]} rows x {cleaned.shape[1]} columns")
    print(f"X_features shape:  {X.shape[0]} rows x {X.shape[1]} columns")
    print(f"y_target shape:    {y.shape[0]} rows x {y.shape[1]} column")
    print("Missing values:    0")
    print("Status:            PASS")
    return 0


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.exit(verify_preprocessing(root))
