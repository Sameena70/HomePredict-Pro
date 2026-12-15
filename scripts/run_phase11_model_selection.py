"""Entry point for Phase 11 Final Model Selection and Held-Out Test Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from homepredict.evaluation.model_selection import select_and_evaluate_final_model


def main() -> int:
    """Select best model from Phase 11 CV, refit on train, evaluate once on test."""
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / "data" / "processed" / "cleaned_dataset.csv"
    phase11_dir = project_root / "reports" / "phase11"
    cv_summary_path = phase11_dir / "cross_validation_results.csv"

    if not cleaned_path.exists() or not cv_summary_path.exists():
        print("ERROR: Cleaned dataset or Phase 11 CV results missing.", file=sys.stderr)
        return 1

    df = pd.read_csv(cleaned_path, keep_default_na=False)
    summary_df = pd.read_csv(cv_summary_path)

    sel = select_and_evaluate_final_model(df, summary_df, phase11_dir)
    te = sel["test_metrics"]

    pd.DataFrame(
        [
            {
                "selected_model": sel["selected_model"],
                "best_params": str(sel["best_params"]),
                "train_rows": sel["train_rows"],
                "test_rows": sel["test_rows"],
                **te,
            }
        ]
    ).to_csv(phase11_dir / "selected_model_summary.csv", index=False)
    pd.DataFrame([te]).to_csv(phase11_dir / "test_set_evaluation.csv", index=False)

    report_md = f"""# Model Selection & Final Test Evaluation — HomePredict Pro

**Selected Model:** `{sel["selected_model"]}`  
**Hyperparameters (Tuned on Train Only):** `{sel["best_params"]}`  
**Held-Out Test Set ({sel["test_rows"]} rows):**  
- **MAE:** ${te["mae"]:,.2f}
- **RMSE:** ${te["rmse"]:,.2f}
- **R²:** {te["r2"]:.4f}

## Nested 5-Fold CV Summary (1,168 Training Rows)
{summary_df.to_string(index=False)}
"""
    (phase11_dir / "MODEL_SELECTION_REPORT.md").write_text(report_md, encoding="utf-8")

    print("=== Phase 11 Model Selection Complete ===")
    print(f"Selected: {sel['selected_model']} | Params: {sel['best_params']}")
    print(f"Test R2: {te['r2']:.4f} | Test RMSE: ${te['rmse']:,.2f} | Test MAE: ${te['mae']:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
