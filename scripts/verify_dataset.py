"""Independent verification script for the raw Ames Housing dataset."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

EXPECTED_ROWS = 1460
EXPECTED_COLS = 81
TARGET_COL = "SalePrice"
CANDIDATE_FEATURE = "GrLivArea"
EXPECTED_SHA256 = "25273b2e062575f43bad23211f4f9d0df28502c95cd8cc84a4172bfe552b6e93"


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 checksum of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_dataset(project_root: Path) -> int:
    """Run integrity, schema, and checksum checks on the raw dataset."""
    raw_path = project_root / "data" / "raw" / "ames_housing_raw.csv"
    if not raw_path.exists():
        print(f"ERROR: Raw dataset not found at {raw_path}", file=sys.stderr)
        return 1

    actual_sha = compute_sha256(raw_path)
    if actual_sha != EXPECTED_SHA256:
        print(
            f"ERROR: SHA-256 mismatch.\n  Expected: {EXPECTED_SHA256}\n  Actual:   {actual_sha}",
            file=sys.stderr,
        )
        return 1

    df = pd.read_csv(raw_path)
    rows, cols = df.shape
    if rows != EXPECTED_ROWS or cols != EXPECTED_COLS:
        print(
            f"ERROR: Unexpected shape {(rows, cols)}; expected {(EXPECTED_ROWS, EXPECTED_COLS)}.",
            file=sys.stderr,
        )
        return 1

    if TARGET_COL not in df.columns:
        print(f"ERROR: Target column '{TARGET_COL}' not found.", file=sys.stderr)
        return 1

    if CANDIDATE_FEATURE not in df.columns:
        print(f"ERROR: Candidate feature '{CANDIDATE_FEATURE}' not found.", file=sys.stderr)
        return 1

    if df[TARGET_COL].isna().any() or (df[TARGET_COL] <= 0).any():
        print(
            f"ERROR: Target column '{TARGET_COL}' has missing or non-positive values.",
            file=sys.stderr,
        )
        return 1

    dup_rows = int(df.duplicated().sum())
    total_missing = int(df.isna().sum().sum())
    missing_cols = int((df.isna().sum() > 0).sum())

    print("=== HomePredict Pro — Raw Dataset Verification ===")
    print(f"File:              {raw_path.relative_to(project_root)}")
    print(f"SHA-256:           {actual_sha} (MATCH)")
    print(f"Shape:             {rows} rows x {cols} columns")
    t_col = df[TARGET_COL]
    c_col = df[CANDIDATE_FEATURE]
    print(
        f"Target ({TARGET_COL}): dtype={t_col.dtype}, missing=0, "
        f"min={t_col.min()}, max={t_col.max()}"
    )
    print(
        f"Candidate ({CANDIDATE_FEATURE}): dtype={c_col.dtype}, missing={int(c_col.isna().sum())}"
    )
    print(f"Missing values:    {total_missing} total across {missing_cols} columns")
    print(f"Duplicate rows:    {dup_rows}")
    print("Status:            PASS")
    return 0


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    sys.exit(verify_dataset(root))
