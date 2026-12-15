"""Fresh-process model reload and prediction consistency check."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.models.inference import predict_sale_price


def main() -> int:
    """Load packaged model in a fresh process and run sample predictions."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    df = pd.read_csv(cleaned_path, keep_default_na=False)

    models_dir = project_root / "models"
    from homepredict.models.inference import load_packaged_model

    _, _, schema = load_packaged_model(models_dir, verify_checksum=True)
    sample = df[schema["required_features"]].head(3)
    res = predict_sale_price(sample, models_dir)

    print("=== Fresh-Process Model Reload ===")
    print(f"Model: {res['model_name']} v{res['model_version']} ({res['unit']})")
    print(f"Sample predictions: {res['predictions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
