# Contributing to HomePredict Pro

1. Create and activate `.venv` (`python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`).
2. Install dev dependencies: `pip install -e ".[dev]"`.
3. Run checks before committing:
   ```powershell
   python -m ruff check .
   python -m ruff format --check .
   python -m pytest -v
   ```
4. Never commit `.env`, `.venv/`, or raw/processed datasets (`data/raw/`, `data/processed/`).
