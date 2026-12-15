# Machine Learning Methodology — HomePredict Pro

**Target Variable:** `Sale_Price`  
**Dataset:** Ames Housing Dataset  
**Document Status:** Phase 1 — Methodology Plan

---

## 1. Predictive Performance vs. Statistical Inference

HomePredict Pro explicitly distinguishes between two complementary goals:
1. **Predictive Performance:** How accurately the model generalizes to unseen properties (measured via out-of-sample MAE, RMSE, R², and K-fold cross-validation).
2. **Statistical Inference & Diagnostics:** Whether Ordinary Least Squares (OLS) assumptions (linearity, independent errors, homoscedasticity, normality of residuals, low multicollinearity) hold for reliable coefficient interpretation.

---

## 2. Simple Linear Regression (SLR)

- **Initial Candidate:** `Gr_Liv_Area → Sale_Price` (subject to availability and suitability verification upon dataset acquisition).
- **Workflow:**
  - Perform reproducible train/test split before any transformation.
  - Fit `sklearn.linear_model.LinearRegression`.
  - Evaluate using MAE, MSE, and R² on both train and test sets.
  - Visualize the regression line against scatter data.
  - Interpret slope ($\beta_1$) and intercept ($\beta_0$) in domain units (dollars per square foot).

---

## 3. Multiple Linear Regression (MLR)

- **Predictor Selection:** Justified combinations of structural, quality, lot, and locational attributes verified during EDA.
- **Preprocessing Pipeline:**
  - `ColumnTransformer` separating numerical and categorical pipelines.
  - **Numerical:** Median/mean imputation (fit on train only) + scaling/power/log transforms where justified.
  - **Categorical:** Frequent/constant imputation + `OneHotEncoder(handle_unknown="ignore")` or ordinal encoding for ordered quality ratings.
- **Leakage Prevention:** All transformers fitted strictly inside the training fold.

---

## 4. Evaluation & Cross-Validation

- **Metrics:** MAE, MSE, RMSE, R², and Adjusted R² (for comparing models with different numbers of predictors).
- **Validation:** K-fold cross-validation (e.g., 5-fold or 10-fold) to assess stability and variance across folds.
- **Generalization Check:** Compare training vs. testing metrics to detect overfitting or underfitting.

---

## 5. Regression Diagnostics

Using `statsmodels` and `matplotlib`/`seaborn`:
- **Linearity:** Predicted vs. actual and residual vs. fitted plots.
- **Homoscedasticity:** Scale-location / residual vs. fitted variance inspection.
- **Residual Normality:** Histogram, Q-Q plot, and normality tests.
- **Multicollinearity:** Variance Inflation Factor (VIF) to identify redundant predictors.
- **Outliers & Influence:** Leverage, Cook's distance, and studentized residuals.

---

## 6. Experimentation & Model Selection

- Compare baseline SLR, raw MLR, transformed/engineered MLR (e.g., log-transformed `Sale_Price` if right-skewed), and feature-selected MLR.
- **Optional Benchmarks:** Ridge and Lasso regression to evaluate whether L2/L1 regularization improves generalization under multicollinearity.
- **Selection Criterion:** Evidence-based choice balancing cross-validated RMSE/MAE, simplicity, interpretability, and diagnostic health. No specific R² or accuracy is promised prior to empirical testing.
