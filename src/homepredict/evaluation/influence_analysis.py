"""Leverage, standardized residuals, and Cook's distance analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def compute_influence_diagnostics(
    model_name: str,
    exog_with_const: np.ndarray,
    y_train: np.ndarray,
    row_ids: pd.Series,
) -> pd.DataFrame:
    """Compute leverage, standardized residuals, and Cook's distance via OLS."""
    ols_fit = sm.OLS(y_train, exog_with_const).fit()
    influence = ols_fit.get_influence()

    leverage = influence.hat_matrix_diag
    cooks_d, _ = influence.cooks_distance
    std_resid = influence.resid_studentized_internal

    n = len(y_train)
    cooks_threshold = 4.0 / n

    df = pd.DataFrame(
        {
            "model": model_name,
            "Id": row_ids.to_numpy(),
            "leverage": np.round(leverage, 6),
            "std_residual": np.round(std_resid, 4),
            "cooks_distance": np.round(cooks_d, 6),
            "high_cooks_d": cooks_d > cooks_threshold,
        }
    )
    return df
