"""Safe numerical and target log1p transformations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor


class LogFeatureTransformer(BaseEstimator, TransformerMixin):
    """Apply log1p safely (clipping negatives at 0) to specified numerical columns."""

    def __init__(self, columns: list[str] | None = None) -> None:
        self.columns = columns or []

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> LogFeatureTransformer:
        """Stateless transformer; returns self."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply np.log1p to configured columns."""
        out = X.copy()
        for col in self.columns:
            if col in out.columns:
                out[col] = np.log1p(np.clip(out[col].to_numpy(dtype=float), 0.0, None))
        return out


def build_log_target_regressor(regressor: BaseEstimator) -> TransformedTargetRegressor:
    """Wrap an estimator with log1p / expm1 target transformation."""
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )
