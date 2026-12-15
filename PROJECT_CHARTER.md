# Project Charter — HomePredict Pro

**Tagline:** Intelligent Property Insights. Accurate Price Predictions.  
**Project Category:** Advanced Machine Learning — Regression  
**Repository Name:** `homepredict-pro`  
**Target Dataset:** Ames Housing Dataset (`Sale_Price`)  
**Current Stage:** Phase 1 — Planning Complete (Implementation Not Started)

---

## 1. Problem Statement

Residential real estate valuation is complex, driven by structural attributes (living area, quality, age), locational factors (neighborhood, zoning), and market conditions. Basic linear regression exercises often stop at a single notebook with unvalidated assumptions, hardcoded paths, and no path to production.

**HomePredict Pro** bridges the gap between foundational statistical learning (Simple and Multiple Linear Regression) and production-grade ML engineering. It establishes a reproducible, modular, and testable system for predicting residential property sale prices (`Sale_Price`) using the Ames Housing Dataset.

---

## 2. Project Objectives

1. **Foundational Mastery & Statistical Rigor:** Implement both Simple Linear Regression (starting with `Gr_Liv_Area → Sale_Price` as an initial candidate) and Multiple Linear Regression with full diagnostic analysis (residuals, homoscedasticity, normality, multicollinearity/VIF, and influential observations).
2. **Production-Oriented Engineering:** Build a modular Python codebase (`src/`) with configuration management, Scikit-learn `Pipeline` and `ColumnTransformer` preprocessing, leakage prevention, and reproducible experiment tracking.
3. **Model Serving & API:** Expose the trained pipeline via a FastAPI service with Pydantic schema validation, structured logging, health checks, and model metadata endpoints.
4. **Quality, Testing & Automation:** Enforce code quality with Ruff, automated unit/integration testing with Pytest, containerization with Docker, and CI/CD via GitHub Actions.
5. **Operational Readiness:** Prepare prediction monitoring, data/model drift checks, and versioned model artifact management.

---

## 3. Scope

### In Scope (Planned Across 16 Phases)
- Project planning, requirements, and architecture design (Phase 1).
- Repository, environment, and configuration setup.
- Ames Housing Dataset acquisition, schema verification, and licensing/attribution documentation.
- Exploratory Data Analysis (EDA) and data cleaning/preprocessing pipelines.
- Simple Linear Regression and Multiple Linear Regression modeling.
- K-fold cross-validation, regression diagnostics, feature engineering, and optional Ridge/Lasso benchmarking.
- Model packaging (`joblib`) with versioned metadata.
- FastAPI prediction service (`GET /`, `GET /health`, `POST /predict`, `GET /model-info`).
- Automated testing, Ruff linting/formatting, Dockerization, GitHub Actions CI/CD, and drift monitoring preparation.

### Out of Scope
- Deep learning or non-linear tree-based ensemble models (e.g., XGBoost, LightGBM) as primary models—the project intentionally focuses on Linear Regression (with Ridge/Lasso as optional regularized linear benchmarks).
- Real-time external MLS/Zillow API integration or live production deployment to cloud infrastructure (prepared via Docker/CI/CD, not deployed to paid cloud services).
- Frontend web UI development.

---

## 4. Target Users & Stakeholders

- **ML Engineers & Data Scientists:** Reviewing modular pipeline design, statistical diagnostics, and reproducibility standards.
- **Technical Recruiters & Hiring Managers:** Evaluating end-to-end ML engineering competence beyond Jupyter notebooks.
- **API Consumers / Downstream Services:** Applications querying `POST /predict` for residential property price estimates.

---

## 5. Expected Outcomes

- A clean, well-documented GitHub repository (`homepredict-pro`) with modular Python scripts.
- Reproducible training and evaluation pipelines with zero data leakage.
- Comprehensive statistical diagnostic reports distinguishing predictive accuracy from inference assumptions.
- A containerized FastAPI prediction service passing automated tests and CI checks.

---

## 6. Limitations & Assumptions

- **Geographic & Temporal Scope:** The Ames Housing Dataset reflects residential sales in Ames, Iowa, over a specific historical period; predictions do not generalize to other markets or current inflation-adjusted prices without retraining.
- **Linearity Assumption:** Linear regression assumes additive, linear relationships (after transformations); non-linear interactions may limit raw predictive ceiling.
- **No Fabricated Metrics:** No accuracy, RMSE, or R² targets are promised prior to dataset acquisition and empirical evaluation.
