# Quality Standards — HomePredict Pro

**Document Status:** Phase 1 — Engineering & ML Standards

---

## 1. Code Quality & Style
- **Modular Python:** All production logic lives in `src/homepredict/` as clean, single-responsibility modules. No lengthy Jupyter notebooks for core logic.
- **Linting & Formatting:** `ruff check` and `ruff format` must pass with zero warnings/errors.
- **Type Hints & Docstrings:** Public functions, classes, and Pydantic models must include type annotations and concise docstrings.
- **No Hardcoded Paths:** Use `pathlib.Path` relative to project root or environment/config variables.

---

## 2. Reproducibility & ML Rigor
- **Random Seeds:** All splits and CV iterators must use a documented, configurable `random_state`.
- **Zero Leakage:** No test-set statistics may influence training preprocessing.
- **Honest Reporting:** Never fabricate metrics, column names, or test results. Report both training and test/CV performance.

---

## 3. Testing & Security
- **Automated Tests:** Every core module and API endpoint must have corresponding `pytest` tests.
- **Input Validation:** API endpoints must reject invalid types, missing required fields, or out-of-bounds values via Pydantic.
- **Error Handling:** Return structured JSON errors without exposing stack traces in production responses.
