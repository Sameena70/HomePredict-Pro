# Risk Register — HomePredict Pro

**Document Status:** Phase 1 — Risk Assessment

| ID | Category | Risk Description | Likelihood | Impact | Mitigation Plan |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **R-01** | Data | Column naming differences across Ames Housing sources (e.g., `Gr_Liv_Area` vs `GrLivArea`). | High | Medium | Verify exact schema in Phase 3 before writing feature configs. |
| **R-02** | Data / ML | Data leakage during imputation, scaling, or outlier handling. | Medium | High | Split train/test first; wrap all preprocessing in Scikit-learn `Pipeline`. |
| **R-03** | ML | Skewed `Sale_Price` or non-linear relationships violating OLS assumptions. | High | Medium | Evaluate residual plots and test `log1p` target transformation empirically. |
| **R-04** | ML | High multicollinearity among correlated housing features (e.g., garage cars vs garage area). | High | Medium | Compute VIF in Phase 9; prune redundant features or benchmark Ridge/Lasso. |
| **R-05** | Security / API | Malformed or out-of-range JSON payloads crashing `/predict`. | Medium | High | Enforce strict Pydantic schemas and structured error handling. |
| **R-06** | Deployment | Environment mismatch between local dev and Docker container. | Medium | Medium | Pin dependencies in `pyproject.toml` and test via Docker + GitHub Actions CI. |
