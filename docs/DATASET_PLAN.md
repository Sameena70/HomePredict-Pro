# Dataset Plan — HomePredict Pro

**Dataset:** Ames Housing Dataset  
**Target Variable:** `SalePrice` *(verified in Phase 3; Phase 1 assumed `Sale_Price`)*  
**Document Status:** Phase 3 — Verified Raw Dataset (`data/raw/ames_housing_raw.csv`)

---

## 1. Source, Licensing & Attribution

- **Origin:** Compiled by Dean De Cock (2011) as a modernized alternative to the Boston Housing dataset, describing residential property sales in Ames, Iowa.
- **Acquisition Plan (Phase 3):** Acquire from a reputable, verifiable source (e.g., OpenML, Kaggle, or `statsmodels`/`scikit-learn` ecosystem) and record the exact URL, download timestamp, checksum/hash, and license terms.
- **Attribution:** Properly cite Dean De Cock's Ames Housing Dataset in `README.md` and model metadata.

---

## 2. Expected Characteristics (To Be Verified in Phase 3–4)

- **Variables:** Expected to contain a mix of continuous numerical features (e.g., living area, lot area), discrete counts (bedrooms, bathrooms, year built), nominal categories (neighborhood, exterior), and ordinal quality/condition ratings.
- **Target (`Sale_Price`):** Continuous positive dollar value; often right-skewed in real estate data, which will be empirically checked before deciding on target transformation (e.g., `log1p`).
- **Initial SLR Candidate:** `GrLivArea` (Above grade living area square feet) — verified in Phase 3 (`int64`, `0` missing).

---

## 3. Data Quality & Validation Plan

Upon acquisition, automated validation will verify:
- Exact row and column counts, column names, and data types.
- Missing value distribution per column (distinguishing true missingness from structural "None" / absence of a feature like a pool or garage).
- Duplicate rows or ID columns (e.g., `Order`, `PID`) that must be excluded from modeling.
- Outliers (e.g., unusually large living areas with low sale prices) and anomalous values.

---

## 4. Data Leakage Risks & Mitigations

- **Risk:** Imputing missing values, scaling features, or encoding rare categories using the full dataset before splitting.
  - **Mitigation:** Perform train/test split first; encapsulate all preprocessing in `Scikit-learn` `Pipeline` / `ColumnTransformer`.
- **Risk:** Including post-sale or identifier columns as predictors.
  - **Mitigation:** Explicitly audit and drop ID/leakage columns during schema validation.
