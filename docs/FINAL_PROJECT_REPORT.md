# Final Project Report — HomePredict Pro

**Project:** HomePredict Pro (`homepredict-pro`)  
**Location:** `C:\Users\Legion\Desktop\homepredict-pro`  
**Status:** Phases 1–15 COMPLETE | Phase 16 PARTIALLY COMPLETE (GitHub push pending authentication)

## 1. Summary
HomePredict Pro delivers a complete, reproducible ML engineering lifecycle on the Ames Housing Dataset (`1,460` rows × `81` columns, target `SalePrice` in USD), progressing from Simple Linear Regression (`Test R²=0.5543`) and Multiple Linear Regression (`Test R²=0.8591`) to `Polynomial_Deg2_Ridge` (`Test R²=0.8599`, `RMSE=$32,782.00`, `MAE=$18,999.98`), packaged with `joblib` (SHA-256 `93e7b29aa6bb8576f01acc0e8851c6c771f48ca92de3d7e8a91daa1d02e114e6`), served via FastAPI, and prepared for Docker and GitHub Actions CI.

## 2. Dataset & Artifact Policy
- **Raw Dataset:** Excluded from Git (`.gitignore`) due to OpenML `licence: NA`.
- **Packaged Model:** `models/homepredict_polynomial_ridge_v1.joblib` (`8,651` bytes) is small and included for reproducible API/CI execution.

## 3. Remaining Limitations
- Docker CLI and GitHub CLI (`gh`) are not installed on this local Windows host; Docker execution and remote GitHub push/CI remain to be run on a Docker/GitHub-authenticated environment.
