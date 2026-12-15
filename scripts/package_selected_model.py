"""Package the Phase 11 selected model and baseline artifact."""

from __future__ import annotations

import sys
from pathlib import Path

from homepredict.models.packaging import package_models


def main() -> int:
    """Run model packaging and print artifact summary."""
    project_root = Path(__file__).resolve().parent.parent
    meta = package_models(project_root)
    sel = meta["selected_model"]
    print("=== Phase 12 Model Packaging Complete ===")
    print(f"Selected: {sel['name']} v{sel['version']} -> models/{sel['artifact_filename']}")
    print(f"SHA-256:  {sel['artifact_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
