"""Verify packaged model artifacts, metadata, schema, and SHA-256 checksums."""

from __future__ import annotations

import sys
from pathlib import Path

from homepredict.models.inference import load_packaged_model


def main() -> int:
    """Verify all Phase 12 artifacts and checksums."""
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    pipeline, meta, schema = load_packaged_model(models_dir, verify_checksum=True)
    print("=== Phase 12 Artifact Verification ===")
    print(f"Model:    {meta['selected_model']['name']} v{meta['selected_model']['version']}")
    print(f"Features: {len(schema['required_features'])} required inputs")
    print(f"SHA-256:  {meta['selected_model']['artifact_sha256']} (MATCH)")
    print("Status:   PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
