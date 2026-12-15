"""Model packaging, metadata, schema, and checksum utilities (Phase 12)."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from homepredict.evaluation.feature_experiments import LOG_CANDIDATE_COLS
from homepredict.features.engineering import ENGINEERED_NUMERICAL_FEATURES
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    build_mlr_pipeline,
)
from homepredict.models.polynomial import POLY_NUM_SUBSET, build_polynomial_pipeline

REQUIRED_RAW_NUMERICAL_INPUTS = SELECTED_NUMERICAL_FEATURES + [
    "YrSold",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
]
REQUIRED_RAW_CATEGORICAL_INPUTS = SELECTED_CATEGORICAL_FEATURES
REQUIRED_RAW_INPUT_FEATURES = REQUIRED_RAW_NUMERICAL_INPUTS + REQUIRED_RAW_CATEGORICAL_INPUTS


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def package_models(project_root: Path) -> dict[str, Any]:
    """Fit selected and baseline pipelines on 1,168 train rows and save artifacts."""
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    if not cleaned_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {cleaned_path}")

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    X = df[REQUIRED_RAW_INPUT_FEATURES].copy()
    y = df["SalePrice"].copy()

    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    eng_num_cols = SELECTED_NUMERICAL_FEATURES + ENGINEERED_NUMERICAL_FEATURES
    selected_pipe = build_polynomial_pipeline(
        numerical_cols=eng_num_cols,
        categorical_cols=SELECTED_CATEGORICAL_FEATURES,
        log_cols=LOG_CANDIDATE_COLS,
        degree=2,
        alpha=10.0,
    )
    selected_pipe.fit(X_train, y_train)

    baseline_pipe = build_mlr_pipeline(SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES)
    baseline_pipe.fit(X_train[SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES], y_train)

    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    sel_file = models_dir / "homepredict_polynomial_ridge_v1.joblib"
    base_file = models_dir / "homepredict_mlr_baseline_v1.joblib"
    joblib.dump(selected_pipe, sel_file)
    joblib.dump(baseline_pipe, base_file)

    sel_sha = compute_sha256(sel_file)
    base_sha = compute_sha256(base_file)
    timestamp = datetime.now(timezone.utc).isoformat()

    metadata = {
        "project_name": "HomePredict Pro",
        "selected_model": {
            "name": "Polynomial_Deg2_Ridge",
            "version": "1.0.0",
            "status": "selected",
            "artifact_filename": sel_file.name,
            "artifact_sha256": sel_sha,
            "hyperparameters": {"degree": 2, "poly_features": POLY_NUM_SUBSET, "alpha": 10.0},
            "log_transformed_features": LOG_CANDIDATE_COLS,
            "engineered_features": ENGINEERED_NUMERICAL_FEATURES,
            "phase11_cv_metrics": {
                "cv_rmse_mean": 30787.19,
                "cv_rmse_std": 4853.86,
                "cv_r2_mean": 0.8393,
                "cv_r2_std": 0.0403,
            },
            "phase11_test_metrics": {"rmse": 32782.00, "mae": 18999.98, "r2": 0.8599},
        },
        "baseline_model": {
            "name": "MLR_Baseline",
            "version": "1.0.0",
            "status": "baseline",
            "artifact_filename": base_file.name,
            "artifact_sha256": base_sha,
            "phase7_test_metrics": {"rmse": 32870.00, "r2": 0.8591},
        },
        "dataset": {
            "name": "Ames Housing (OpenML house_prices v1)",
            "target": "SalePrice",
            "target_unit": "USD",
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "holdout_test_rows": int(len(X_test)),
            "test_size": 0.2,
            "random_state": 42,
            "holdout_used_for_fitting": False,
        },
        "environment": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
        },
        "training_timestamp_utc": timestamp,
        "security_note": "Load joblib artifacts only from trusted project builds.",
    }

    schema = {
        "required_features": REQUIRED_RAW_INPUT_FEATURES,
        "numerical_features": REQUIRED_RAW_NUMERICAL_INPUTS,
        "categorical_features": REQUIRED_RAW_CATEGORICAL_INPUTS,
        "extra_columns_policy": "reject",
        "unknown_categories_policy": "ignore (encoded as all zeros)",
        "output": {"target": "SalePrice", "unit": "USD", "must_be_finite": True},
    }

    manifest = {
        "selected_artifact": sel_file.name,
        "baseline_artifact": base_file.name,
        "metadata_file": "model_metadata.json",
        "schema_file": "feature_schema.json",
        "checksums_file": "checksums.sha256",
    }

    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (models_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (models_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (models_dir / "checksums.sha256").write_text(
        f"{sel_sha}  {sel_file.name}\n{base_sha}  {base_file.name}\n", encoding="utf-8"
    )
    return metadata
