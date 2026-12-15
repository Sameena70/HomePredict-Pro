# Technology Stack — HomePredict Pro

**Document Status:** Phase 1 — Stack Specification

---

## 1. Core Tools & Justification

| Tool | Classification | Purpose & Justification |
| :--- | :--- | :--- |
| **Python** | Essential | Primary language for ML, data processing, and API serving. |
| **Pandas & NumPy** | Essential | Tabular data manipulation, numerical operations, and array handling. |
| **Scikit-learn** | Essential | `Pipeline`, `ColumnTransformer`, `LinearRegression`, Ridge/Lasso, CV, metrics. |
| **Statsmodels** | Essential | OLS summary tables, p-values, VIF, and statistical regression diagnostics. |
| **Matplotlib & Seaborn** | Essential | EDA visualizations, regression lines, residual and Q-Q plots. |
| **Joblib** | Essential | Efficient serialization of fitted Scikit-learn pipelines. |
| **FastAPI & Pydantic** | Essential | High-performance REST API with automatic OpenAPI docs and strict schema validation. |
| **Pytest** | Essential | Automated unit and API integration testing. |
| **Ruff** | Essential | Fast linting and formatting to enforce code quality. |
| **Docker** | Essential | Reproducible containerized execution of the prediction service. |
| **Git & GitHub / Actions** | Essential | Version control, collaboration, and automated CI/CD checks. |

---

## 2. Optional Tools Policy

- Additional tools (e.g., MLflow, DVC, or cloud-specific SDKs) will **not** be added unless a concrete Phase 2+ requirement justifies them, avoiding unnecessary complexity and overengineering.
