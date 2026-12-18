from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from pathlib import Path

from src.trainer import MODELS_DIR, OUTPUTS_DIR, train_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train ZnFe2O4 and AFe2O4 synthesis & properties ML models (70/30 split + Group CV)."
    )
    parser.add_argument("--test-size", type=float, default=0.30, help="Test split fraction (default: 0.30)")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory for .joblib models")
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR, help="Directory for metrics & plots")
    args = parser.parse_args()

    metrics_rows, registry = train_all(
        test_size=args.test_size,
        random_state=args.random_state,
        models_dir=args.models_dir,
        outputs_dir=args.outputs_dir,
    )

    print(f"Trained {len(registry['models'])} models across 6 dataset specs.")
    print(f"Saved model registry to: {args.models_dir / 'registry.json'}")
    print(f"Saved metrics summary to: {args.outputs_dir / 'metrics_summary.csv'}")
    for row in metrics_rows:
        if row["task_type"] == "regression":
            r2_str = f"{row['test_r2']:.3f}" if row["test_r2"] is not None else "N/A"
            gr2_str = f"{row['group_cv_r2']:.3f}" if row["group_cv_r2"] is not None else "N/A"
            print(
                f"  [{row['dataset']:15s}] {row['target']:25s} | "
                f"n={row['n_total']:3d} ({row['n_train']}/{row['n_test']}) | "
                f"{row['best_model']:16s} | R2={r2_str:>7s} GroupR2={gr2_str:>7s} RMSE={row['test_rmse']:.4g}"
            )
        else:
            auc_str = f"{row['test_roc_auc']:.3f}" if row["test_roc_auc"] is not None else "N/A"
            gacc_str = f"{row['group_cv_accuracy']:.3f}" if row["group_cv_accuracy"] is not None else "N/A"
            print(
                f"  [{row['dataset']:15s}] {row['target']:25s} | "
                f"n={row['n_total']:3d} ({row['n_train']}/{row['n_test']}) | "
                f"{row['best_model']:16s} | Acc={row['test_accuracy']:.3f} GroupAcc={gacc_str} AUC={auc_str}"
            )


if __name__ == "__main__":
    main()
