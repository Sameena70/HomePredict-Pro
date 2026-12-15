# Testing & Code Quality — HomePredict Pro

- **Test Suite:** `python -m pytest --cov=src/homepredict --cov-report=term-missing -v` (`33 passed`, `66%` overall statement coverage).
- **Lint & Format:** `python -m ruff check .` and `python -m ruff format --check .` (`All checks passed!`).
- **Dependency Check:** `python -m pip check` (`No broken requirements found.`).
- **Artifact Verification:** `python scripts/verify_model_artifacts.py` (`SHA-256 MATCH`).
