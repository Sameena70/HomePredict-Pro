# Changelog — HomePredict Pro

## [1.0.0] — 2026-12-15
- **Phases 1–5:** Project planning, `.venv` & Git setup, Ames Housing acquisition (`1,460 × 81`), EDA, and leakage-free preprocessing.
- **Phases 6–9:** Simple Linear Regression (`R²=0.5543`), Multiple Linear Regression (`R²=0.8591`), 5-fold CV, and regression diagnostics (VIF, Breusch-Pagan, Shapiro-Wilk, Cook's D).
- **Phases 10–11:** Feature engineering (`PropertyFeatureEngineer`, `LogFeatureTransformer`), nested CV selection of `Polynomial_Deg2_Ridge` (`Test R²=0.8599`, `RMSE=$32,782.00`, `MAE=$18,999.98`).
- **Phases 12–15:** Joblib packaging with SHA-256 verification, FastAPI service (`/`, `/health`, `/api/v1/model/info`, `/api/v1/predict`, `/api/v1/predict/batch`, `/metrics`), `33` Pytest tests (`66%` coverage), Ruff, Dockerfile, Docker Compose, and GitHub Actions CI.
- **Phase 16:** Final documentation, `LICENSE`, `FINAL_PROJECT_REPORT.md`, `FINAL_VERIFICATION_REPORT.md`, and local Git repository preparation.
