# Model Card — `Polynomial_Deg2_Ridge` v1.0.0

- **Model:** Polynomial Regression (degree 2 on `GrLivArea`, `TotalBsmtSF`, `OverallQual`) + Ridge (`alpha=10.0`)
- **Artifact:** `models/homepredict_polynomial_ridge_v1.joblib` (SHA-256: `93e7b29aa6bb8576f01acc0e8851c6c771f48ca92de3d7e8a91daa1d02e114e6`)
- **Training Data:** Ames Housing (`1,168` training rows, `random_state=42`; `292` holdout test rows untouched)
- **Nested 5-Fold CV:** RMSE `$30,787.19 ± $4,853.86`, R² `0.8393 ± 0.0403`
- **Held-Out Test (`292` rows):** R² `0.8599`, RMSE `$32,782.00`, MAE `$18,999.98`
- **Limitations:** Trained on historical Ames, Iowa residential sales; does not generalize to other markets or inflation-adjusted prices without retraining.
