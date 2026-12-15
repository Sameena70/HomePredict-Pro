# Requirements Specification — HomePredict Pro

**Document Status:** Phase 1 — Baseline Specification  
**System:** HomePredict Pro (`homepredict-pro`)

---

## 1. Functional Requirements

### 1.1 Data & Preprocessing
- **FR-01:** The system shall ingest the Ames Housing Dataset from a verified local or programmatic source and validate its schema against expected column types and target variable (`Sale_Price`).
- **FR-02:** All preprocessing (imputation, scaling, encoding, feature engineering) shall be encapsulated inside Scikit-learn `Pipeline` and `ColumnTransformer` objects fitted exclusively on training data.
- **FR-03:** The system shall support both Simple Linear Regression (single predictor, e.g., `Gr_Liv_Area`) and Multiple Linear Regression (justified multi-feature set).

### 1.2 Modeling, Evaluation & Diagnostics
- **FR-04:** The training pipeline shall compute and log MAE, MSE, RMSE, R², and Adjusted R² on both training and test sets, alongside K-fold cross-validation metrics.
- **FR-05:** The diagnostics module shall evaluate linearity, residual distribution, homoscedasticity, normality, multicollinearity (VIF), and influential observations/outliers.
- **FR-06:** The experimentation workflow shall support feature transformations, feature selection, and optional Ridge/Lasso benchmarking for evidence-based model selection.

### 1.3 Model Packaging & Serving API
- **FR-07:** The trained preprocessing + model pipeline shall be serialized with `joblib` alongside a structured metadata file (model version, feature list, training timestamp, metrics).
- **FR-08:** The FastAPI service shall expose:
  - `GET /`: Service welcome and basic API information.
  - `GET /health`: Liveness/readiness check confirming model artifact availability.
  - `POST /predict`: Accepts validated property features via Pydantic and returns predicted `Sale_Price` with metadata.
  - `GET /model-info`: Returns active model version, feature schema, and evaluation summary.

---

## 2. Non-Functional Requirements

- **NFR-01 (Reproducibility):** All random splits, cross-validation folds, and model runs shall use explicit, configurable random seeds.
- **NFR-02 (Modularity):** Implementation shall use modular Python scripts rather than monolithic Jupyter notebooks.
- **NFR-03 (Portability):** No machine-specific absolute paths shall be hardcoded; configuration shall use relative paths, environment variables, or config files.
- **NFR-04 (Maintainability):** Code shall adhere to PEP 8 / Ruff standards with clear docstrings and type hints.

---

## 3. Machine Learning & Data Requirements

- **MLR-01 (Leakage Prevention):** Train/test splitting shall occur before any target-dependent or distribution-dependent transformation (scaling, imputation, encoding, outlier removal).
- **MLR-02 (No Unverified Claims):** Column names, missing-value counts, and performance metrics shall only be reported after empirical verification on the acquired dataset.

---

## 4. Testing & Quality Requirements

- **TQR-01:** Unit tests (`pytest`) shall cover data validation, preprocessing transformations, feature engineering, and model training/prediction contracts.
- **TQR-02:** API integration tests shall verify all four endpoints (`GET /`, `GET /health`, `POST /predict`, `GET /model-info`), including valid payloads and malformed input error handling (HTTP 422/400).
- **TQR-03:** Linting and formatting checks (`ruff`) shall pass with zero errors prior to merge/release.

---

## 5. Security & Reliability Requirements

- **SRR-01 (Input Validation):** All API inputs shall be strictly validated using Pydantic schemas to prevent malformed data or injection issues.
- **SRR-02 (Error Handling & Logging):** The API shall use structured logging and return clean, non-leaking error responses on invalid inputs or internal failures.
- **SRR-03 (Containerization):** The application shall run cleanly inside a Docker container with pinned dependencies and a non-root user where practical.
