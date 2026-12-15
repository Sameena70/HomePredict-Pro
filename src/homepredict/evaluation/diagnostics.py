"""Phase 9 Regression Diagnostics orchestrator and VIF/report generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

from homepredict.evaluation.influence_analysis import compute_influence_diagnostics
from homepredict.evaluation.residual_analysis import (
    compute_residual_stats,
    generate_residual_plots,
    run_assumption_tests,
)
from homepredict.models.multiple_regression import (
    SELECTED_CATEGORICAL_FEATURES,
    SELECTED_NUMERICAL_FEATURES,
    build_mlr_pipeline,
)


def compute_numerical_vif(X_num: pd.DataFrame) -> pd.DataFrame:
    """Compute VIF for numerical predictors on the training set (no target)."""
    X_const = sm.add_constant(X_num.astype(float))
    rows = []
    for idx, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(X_const.to_numpy(), idx))
        rows.append({"feature": col, "vif": round(vif_val, 4)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False)


def run_phase9_diagnostics(
    df_cleaned: pd.DataFrame,
    row_ids: pd.Series,
    phase9_dir: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Run full Phase 9 diagnostics on the 80% training split only."""
    phase9_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = phase9_dir / "figures"

    all_cols = SELECTED_NUMERICAL_FEATURES + SELECTED_CATEGORICAL_FEATURES
    X = df_cleaned[all_cols].copy()
    y = df_cleaned["SalePrice"].copy()

    X_train, _, y_train, _, ids_train, _ = train_test_split(
        X, y, row_ids, test_size=test_size, random_state=random_state
    )
    y_train_arr = y_train.to_numpy(dtype=float)

    # 1. SLR on training split
    slr = LinearRegression().fit(X_train[["GrLivArea"]], y_train_arr)
    slr_pred = slr.predict(X_train[["GrLivArea"]])
    slr_resid = y_train_arr - slr_pred
    slr_exog = sm.add_constant(X_train[["GrLivArea"]].to_numpy(dtype=float))

    # 2. MLR on training split
    mlr = build_mlr_pipeline(SELECTED_NUMERICAL_FEATURES, SELECTED_CATEGORICAL_FEATURES)
    mlr.fit(X_train, y_train_arr)
    mlr_pred = mlr.predict(X_train)
    mlr_resid = y_train_arr - mlr_pred
    X_mlr_trans = mlr.named_steps["preprocessor"].transform(X_train)
    mlr_exog = sm.add_constant(X_mlr_trans.astype(float))

    # Residual stats & assumption tests
    resid_stats_df = pd.DataFrame(
        [
            compute_residual_stats("SLR", slr_resid),
            compute_residual_stats("MLR", mlr_resid),
        ]
    )
    assump_df = pd.DataFrame(
        run_assumption_tests("SLR", slr_resid, slr_exog)
        + run_assumption_tests("MLR", mlr_resid, mlr_exog)
    )

    # VIF on numerical predictors
    vif_df = compute_numerical_vif(X_train[SELECTED_NUMERICAL_FEATURES])

    # Influence diagnostics
    inf_slr = compute_influence_diagnostics("SLR", slr_exog, y_train_arr, ids_train)
    inf_mlr = compute_influence_diagnostics("MLR", mlr_exog, y_train_arr, ids_train)
    inf_df = pd.concat([inf_slr, inf_mlr], ignore_index=True)

    # Figures
    figs_slr = generate_residual_plots("SLR", y_train_arr, slr_pred, slr_resid, figures_dir)
    figs_mlr = generate_residual_plots("MLR", y_train_arr, mlr_pred, mlr_resid, figures_dir)

    # Summary CSV
    summary_df = pd.DataFrame(
        [
            {
                "model": "SLR",
                "train_rows": len(X_train),
                "high_cooks_d_count": int(inf_slr["high_cooks_d"].sum()),
                "max_cooks_d": float(inf_slr["cooks_distance"].max()),
            },
            {
                "model": "MLR",
                "train_rows": len(X_train),
                "high_cooks_d_count": int(inf_mlr["high_cooks_d"].sum()),
                "max_cooks_d": float(inf_mlr["cooks_distance"].max()),
            },
        ]
    )

    resid_stats_df.to_csv(phase9_dir / "residual_statistics.csv", index=False)
    assump_df.to_csv(phase9_dir / "assumption_tests.csv", index=False)
    vif_df.to_csv(phase9_dir / "vif_results.csv", index=False)
    inf_df.to_csv(phase9_dir / "influence_diagnostics.csv", index=False)
    summary_df.to_csv(phase9_dir / "diagnostic_summary.csv", index=False)

    top_vif = ", ".join(f"{r['feature']} ({r['vif']})" for _, r in vif_df.head(5).iterrows())
    all_figs = ", ".join(figs_slr + figs_mlr)
    report_md = f"""# Regression Diagnostics & Statistical Analysis — HomePredict Pro

**Scope:** Training Set Only ({len(X_train)} rows, `random_state={random_state}`)  
**Note:** Diagnostics describe the fitted training models; no rows or features were removed.

## 1. Assumption Tests Summary
- **Breusch-Pagan (Homoscedasticity):** Tests constant residual variance.
- **Shapiro-Wilk & Jarque-Bera (Normality):** Formal tests are sensitive to minor
  deviations at n={len(X_train)}; interpret alongside Q-Q plots.
- **Durbin-Watson (Independence):** Cross-sectional housing data; ordering is not temporal.

## 2. Multicollinearity (Numerical VIF)
- Top VIF features: {top_vif}
- Note: Categorical one-hot encoded features are not included in this numerical VIF table.

## 3. Outlier & Influence Analysis
- SLR observations with Cook's D > 4/n: {int(inf_slr["high_cooks_d"].sum())}
- MLR observations with Cook's D > 4/n: {int(inf_mlr["high_cooks_d"].sum())}
- All observations are preserved; flagged points warrant domain inspection in Phase 10.

## 4. Generated Figures (`reports/phase9/figures/`)
{all_figs}
"""
    (phase9_dir / "REGRESSION_DIAGNOSTICS_REPORT.md").write_text(report_md, encoding="utf-8")

    return {
        "residual_statistics": resid_stats_df,
        "assumption_tests": assump_df,
        "vif_results": vif_df,
        "influence_diagnostics": inf_df,
        "diagnostic_summary": summary_df,
    }
