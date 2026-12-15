# Project Architecture — HomePredict Pro

**Document Status:** Phase 1 — Architectural Design  
**System:** HomePredict Pro (`homepredict-pro`)

---

## 1. Architectural Principles

- **Modular Separation of Concerns:** Data ingestion, validation, preprocessing, training, diagnostics, packaging, and serving are isolated into dedicated Python modules.
- **Pipeline-First ML:** Preprocessing and estimation are unified in a single Scikit-learn `Pipeline` to guarantee identical transformations at training and inference time.
- **Configuration-Driven:** Paths, hyperparameters, random seeds, and feature lists are managed centrally rather than hardcoded.

---

## 2. Proposed Repository Structure (Planned for Phase 2+)

```text
homepredict-pro/
├── configs/                # YAML/JSON configuration files (paths, seeds, features)
├── data/                   # Local data directory (gitignored raw/processed data)
├── artifacts/              # Saved model pipelines (.joblib) and metadata (.json)
├── reports/                # Diagnostic plots, EDA summaries, evaluation outputs
├── src/
│   └── homepredict/
│       ├── data/           # Dataset loading and schema validation
│       ├── features/       # Feature engineering and preprocessing pipelines
│       ├── models/         # Simple/Multiple Linear Regression training & selection
│       ├── evaluation/     # Metrics, cross-validation, and regression diagnostics
│       ├── monitoring/     # Drift detection and prediction logging prep
│       └── api/            # FastAPI app, Pydantic schemas, and endpoints
├── tests/                  # Pytest unit and API integration tests
├── .github/workflows/      # GitHub Actions CI/CD pipelines
├── Dockerfile              # Container definition for the prediction service
└── pyproject.toml          # Dependencies, Ruff, and Pytest configuration
```

---

## 3. Component Responsibilities

| Component | Responsibility |
| :--- | :--- |
| **Data Module** | Acquires/loads Ames Housing data, verifies schema, checks missingness and target integrity. |
| **Features Module** | Builds `ColumnTransformer` (imputation, scaling, encoding) and domain-specific feature engineering. |
| **Models Module** | Trains Simple Linear Regression, Multiple Linear Regression, and optional Ridge/Lasso benchmarks; serializes artifacts via `joblib`. |
| **Evaluation Module** | Computes MAE, MSE, RMSE, R², Adjusted R², K-fold CV, and runs Statsmodels/residual diagnostics (VIF, homoscedasticity, normality). |
| **API Module** | Serves `GET /`, `GET /health`, `POST /predict`, and `GET /model-info` using FastAPI and Pydantic. |
| **Monitoring Module** | Prepares structured prediction logging and basic data/model drift checks. |

---

## 4. Training & Inference Flows

### Training Flow

```mermaid
flowchart LR
    A[Raw Ames Dataset] --> B[Data Validation]
    B --> C[Train/Test Split]
    C --> D[Scikit-learn Pipeline: ColumnTransformer + LinearRegression]
    D --> E[K-Fold CV & Test Evaluation]
    E --> F[Regression Diagnostics & VIF]
    F --> G[Joblib Model + Metadata Artifact]
```

### Prediction Flow

```mermaid
flowchart LR
    A[Client Request: POST /predict] --> B[Pydantic Input Validation]
    B --> C[Load Versioned Joblib Pipeline]
    C --> D[Transform & Predict Sale_Price]
    D --> E[Structured Logging & Drift Hook]
    E --> F[JSON Response]
```
