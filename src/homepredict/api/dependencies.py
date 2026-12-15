"""Cached model dependency loader for FastAPI."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from homepredict.api.config import settings
from homepredict.api.exceptions import ModelLoadError
from homepredict.models.inference import load_packaged_model


@lru_cache(maxsize=1)
def get_model_bundle() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load and cache the verified model pipeline, metadata, and schema once per process."""
    try:
        return load_packaged_model(settings.models_dir, verify_checksum=True)
    except Exception as exc:
        raise ModelLoadError(str(exc)) from exc
