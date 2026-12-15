"""Domain-specific property feature engineering for Ames Housing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_NUMERICAL_FEATURES = [
    "TotalLivingAndBsmtSF",
    "HouseAgeAtSale",
    "YearsSinceRemod",
    "TotalBathrooms",
    "HasGarage",
]


class PropertyFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-justified property size, age, and amenity features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> PropertyFeatureEngineer:
        """Stateless transformer; returns self."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features while preserving row count and index."""
        out = X.copy()
        out["TotalLivingAndBsmtSF"] = out["GrLivArea"] + out["TotalBsmtSF"]
        out["HouseAgeAtSale"] = np.maximum(0, out["YrSold"] - out["YearBuilt"])
        out["YearsSinceRemod"] = np.maximum(0, out["YrSold"] - out["YearRemodAdd"])
        out["TotalBathrooms"] = (
            out["FullBath"]
            + 0.5 * out["HalfBath"]
            + out["BsmtFullBath"]
            + 0.5 * out["BsmtHalfBath"]
        )
        out["HasGarage"] = (out["GarageCars"] > 0).astype(int)
        return out
