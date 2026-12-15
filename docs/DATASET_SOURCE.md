# Dataset Source & Provenance — HomePredict Pro

- **Dataset Name:** Ames Housing (`house_prices`, version `1`)
- **OpenML ID:** `42165`
- **OpenML URL:** `https://www.openml.org/d/42165`
- **Original Data URL:** `https://www.kaggle.com/c/house-prices-advanced-regression-techniques/overview`
- **Original Author / Attribution:** Dean De Cock (2011), Ames Housing Dataset
- **License & Usage:** OpenML metadata lists `licence: NA` (publicly visible OpenML dataset). Raw data is kept local in `data/raw/` and excluded from Git via `.gitignore` (`data/raw/*`).
- **Acquisition Method:** `sklearn.datasets.fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")` (`scikit-learn 1.10.0`)
- **Download Date:** `2026-12-14`
- **Saved File:** `data/raw/ames_housing_raw.csv` (CSV, `457,187` bytes)
- **SHA-256 Checksum:** `25273b2e062575f43bad23211f4f9d0df28502c95cd8cc84a4172bfe552b6e93`
