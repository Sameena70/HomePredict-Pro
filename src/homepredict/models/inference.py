"""Reusable model loading, schema validation, and prediction utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from homepredict.models.packaging import compute_sha256


def load_packaged_model(
    models_dir: Path, verify_checksum: bool = True
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the selected model pipeline, metadata, and feature schema."""
    meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    schema = json.loads((models_dir / "feature_schema.json").read_text(encoding="utf-8"))

    sel_info = meta["selected_model"]
    artifact_path = models_dir / sel_info["artifact_filename"]
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")

    if verify_checksum:
        actual_sha = compute_sha256(artifact_path)
        expected_sha = sel_info["artifact_sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {artifact_path.name}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

    pipeline = joblib.load(artifact_path)
    return pipeline, meta, schema


def validate_input_dataframe(df: pd.DataFrame, schema: dict[str, Any]) -> pd.DataFrame:
    """Validate incoming DataFrame against feature_schema.json."""
    required = schema["required_features"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    extra = [c for c in df.columns if c not in required]
    if extra and schema.get("extra_columns_policy") == "reject":
        raise ValueError(f"Unexpected extra columns: {extra}")

    ordered = df[required].copy()
    for col in schema["numerical_features"]:
        if not pd.api.types.is_numeric_dtype(ordered[col]):
            raise TypeError(f"Numerical feature '{col}' must have a numeric dtype.")
    return ordered


def predict_sale_price(df: pd.DataFrame, models_dir: Path) -> dict[str, Any]:
    """Validate input, run prediction, and return structured USD results."""
    pipeline, meta, schema = load_packaged_model(models_dir, verify_checksum=True)
    validated_df = validate_input_dataframe(df, schema)
    preds = pipeline.predict(validated_df)

    if not np.isfinite(preds).all():
        raise ValueError("Model produced non-finite predictions.")

    return {
        "model_name": meta["selected_model"]["name"],
        "model_version": meta["selected_model"]["version"],
        "unit": "USD",
        "predictions": [round(float(p), 2) for p in preds],
    }
