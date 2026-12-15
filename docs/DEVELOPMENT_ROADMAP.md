# Development Roadmap — HomePredict Pro

**Document Status:** Phase 1 — 16-Phase Lifecycle Plan

| Phase | Title | Key Activities | Primary Deliverables | Acceptance Criteria |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Project Planning & Requirements** | Define charter, requirements, architecture, ML methodology, dataset plan, risks, and roadmap. | 12 planning Markdown documents in `homepredict-pro`. | All 12 documents exist, are project-specific, and no Phase 2 code is started. |
| **2** | **Repository & Environment Setup** | Initialize Git, `pyproject.toml`, virtual environment, `src/` layout, Ruff, and Pytest config. | Repo skeleton, `pyproject.toml`, `.gitignore`. | `ruff` and `pytest` run cleanly on baseline setup. |
| **3** | **Dataset Acquisition & Verification** | Download Ames Housing Dataset, verify source/license, check schema and target `Sale_Price`. | Verified raw dataset + data manifest. | Schema, row count, and column names verified without errors. |
| **4** | **Exploratory Data Analysis (EDA)** | Analyze distributions, missingness, correlations, outliers, and `Gr_Liv_Area` vs `Sale_Price`. | EDA script & summary report/plots in `reports/`. | All key distributions, skewness, and missing patterns documented. |
| **5** | **Data Cleaning & Preprocessing** | Build `ColumnTransformer` pipelines for imputation, encoding, and scaling; prevent leakage. | `src/homepredict/features/` preprocessing module. | Pipeline fits on train only and transforms train/test cleanly. |
| **6** | **Simple Linear Regression (SLR)** | Train `Gr_Liv_Area → Sale_Price` (or verified candidate), compute MAE/MSE/R², plot line. | SLR training script, metrics, regression plot. | Reproducible SLR metrics and coefficient interpretation logged. |
| **7** | **Multiple Linear Regression (MLR)** | Train MLR with justified property features inside Scikit-learn `Pipeline`. | MLR training script and baseline metrics. | Pipeline trains end-to-end with zero data leakage. |
| **8** | **Model Evaluation & Cross-Validation** | Compute MAE, MSE, RMSE, R², Adjusted R², and K-fold CV; compare train vs test. | Evaluation module & CV report. | Train, test, and K-fold CV metrics recorded consistently. |
| **9** | **Regression Diagnostics & Statistical Analysis** | Run Statsmodels OLS, residual plots, homoscedasticity, normality, VIF, Cook's distance. | Diagnostics module & visual/statistical report. | All OLS assumptions and VIF values documented. |
| **10** | **Feature Engineering & Selection** | Engineer domain features (e.g., total SF, property age), test target/feature transforms. | Updated feature engineering module. | Transformations justified by CV and diagnostic improvements. |
| **11** | **Model Experimentation & Selection** | Compare feature sets, multicollinearity treatments, and optional Ridge/Lasso benchmarks. | Experiment comparison table & final model choice. | Evidence-based final model selected and justified. |
| **12** | **Model Packaging & Artifact Management** | Serialize final `Pipeline` with `joblib` and save versioned JSON metadata. | `artifacts/` model `.joblib` + `metadata.json`. | Artifact loads cleanly and reproduces test predictions. |
| **13** | **Prediction API Development** | Build FastAPI app (`GET /`, `GET /health`, `POST /predict`, `GET /model-info`) + Pydantic. | `src/homepredict/api/` service. | All 4 endpoints respond correctly with schema validation. |
| **14** | **Automated Testing & Code Quality** | Write Pytest unit/API tests; enforce Ruff linting and formatting. | `tests/` suite passing, clean `ruff` run. | 100% of unit & API tests pass; zero Ruff errors. |
| **15** | **Docker, CI/CD & Monitoring Prep** | Create `Dockerfile`, GitHub Actions workflow, structured logging, and drift check hooks. | `Dockerfile`, `.github/workflows/ci.yml`, monitoring module. | Docker image builds & serves API; CI passes. |
| **16** | **Final Verification, Docs & GitHub Publication** | Update README with verified results, run full end-to-end check, push to GitHub. | Published `homepredict-pro` GitHub repository. | All checks pass; documentation matches final implementation. |
