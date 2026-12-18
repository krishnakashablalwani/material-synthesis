from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.featurizer import (
    DATASET_SPECS,
    SIGNED_TARGETS,
    DatasetSpec,
    load_dataset,
    make_train_test_split,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

HEADLINE_PLOTS = {
    ("znfe2o4", "band_gap_direct_eV"),
    ("znfe2o4", "crystallite_size_nm"),
    ("znfe2o4_tp", "a_angstrom"),
    ("afe2o4_dft", "band_gap_eV"),
    ("afe2o4_dft", "formation_energy_eV_atom"),
    ("afe2o4_dft", "volume_per_atom_A3"),
    ("afe2o4_tp", "volume_per_formula_A3"),
    ("afe2o4_tp_cubic", "a_angstrom"),
    ("afe2o4_exp", "band_gap_eV"),
}


class BoundedRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, estimator: Any = None, lower_bound: float | None = None) -> None:
        self.estimator = estimator
        self.lower_bound = lower_bound

    def fit(self, X: Any, y: Any) -> "BoundedRegressor":
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        preds = np.asarray(self.estimator_.predict(X), dtype=float)
        if self.lower_bound is not None:
            preds = np.maximum(preds, self.lower_bound)
        return preds


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _regression_candidates(
    random_state: int = 42, lower_bound: float | None = None
) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "Ridge": (
            BoundedRegressor(Ridge(), lower_bound=lower_bound),
            {"model__estimator__alpha": [0.1, 1.0, 10.0, 50.0]},
        ),
        "Lasso": (
            BoundedRegressor(
                Lasso(max_iter=20000, tol=1e-3, random_state=random_state),
                lower_bound=lower_bound,
            ),
            {"model__estimator__alpha": [0.001, 0.01, 0.1, 1.0]},
        ),
        "RandomForest": (
            BoundedRegressor(
                RandomForestRegressor(random_state=random_state),
                lower_bound=lower_bound,
            ),
            {
                "model__estimator__n_estimators": [100],
                "model__estimator__max_depth": [None, 6],
                "model__estimator__min_samples_leaf": [1, 2],
            },
        ),
        "ExtraTrees": (
            BoundedRegressor(
                ExtraTreesRegressor(random_state=random_state),
                lower_bound=lower_bound,
            ),
            {
                "model__estimator__n_estimators": [100],
                "model__estimator__max_depth": [None, 6],
                "model__estimator__min_samples_leaf": [1, 2],
            },
        ),
        "GradientBoosting": (
            BoundedRegressor(
                GradientBoostingRegressor(random_state=random_state),
                lower_bound=lower_bound,
            ),
            {
                "model__estimator__n_estimators": [100],
                "model__estimator__learning_rate": [0.05, 0.1],
                "model__estimator__max_depth": [2, 3],
            },
        ),
    }


def _classification_candidates(random_state: int = 42) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=5000, random_state=random_state),
            {
                "model__C": [0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state),
            {
                "model__n_estimators": [100],
                "model__max_depth": [None, 6],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(random_state=random_state),
            {
                "model__n_estimators": [100],
                "model__max_depth": [None, 6],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "model__n_estimators": [100],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def _select_and_fit_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    spec: DatasetSpec,
    lower_bound: float | None,
    random_state: int = 42,
) -> tuple[Pipeline, str, dict[str, Any], float | None]:
    n_train = len(X_train)
    n_splits = min(5, n_train)
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    best_score = -np.inf
    best_name = ""
    best_pipe: Pipeline | None = None
    best_params: dict[str, Any] = {}

    for name, (estimator, param_grid) in _regression_candidates(random_state, lower_bound).items():
        prep = build_preprocessor(spec.numeric_features, spec.categorical_features)
        pipe = Pipeline([("prep", prep), ("model", clone(estimator))])
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            refit=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)

        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_name = name
            best_pipe = search.best_estimator_
            best_params = dict(search.best_params_)

    assert best_pipe is not None
    return best_pipe, best_name, best_params, float(-best_score)


def _select_and_fit_classification(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    spec: DatasetSpec,
    random_state: int = 42,
) -> tuple[Pipeline, str, dict[str, Any], float]:
    min_class = int(y_train.value_counts().min())
    if min_class >= 2:
        n_splits = min(5, min_class)
        cv: Any = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    else:
        cv = KFold(
            n_splits=min(5, len(X_train)), shuffle=True, random_state=random_state
        )

    best_score = -np.inf
    best_name = ""
    best_pipe: Pipeline | None = None
    best_params: dict[str, Any] = {}

    for name, (estimator, param_grid) in _classification_candidates(random_state).items():
        prep = build_preprocessor(spec.numeric_features, spec.categorical_features)
        pipe = Pipeline([("prep", prep), ("model", clone(estimator))])
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=1,
            refit=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search.fit(X_train, y_train)

        if search.best_score_ > best_score:
            best_score = float(search.best_score_)
            best_name = name
            best_pipe = search.best_estimator_
            best_params = dict(search.best_params_)

    assert best_pipe is not None
    return best_pipe, best_name, best_params, float(best_score)


def _compute_group_cv(
    df: pd.DataFrame,
    spec: DatasetSpec,
    target_col: str,
    task_type: str,
    template_pipe: Pipeline,
) -> dict[str, Any]:
    valid_df = df.loc[df[target_col].notna() & df[spec.group_col].notna()].copy()
    groups = valid_df[spec.group_col].astype(str)
    n_groups = int(groups.nunique())

    result: dict[str, Any] = {
        "group_cv_col": spec.group_col,
        "n_groups": n_groups,
        "group_cv_strategy": None,
        "group_cv_r2": None,
        "group_cv_rmse": None,
        "group_cv_mae": None,
        "group_cv_accuracy": None,
        "group_cv_f1_macro": None,
    }
    if n_groups < 2:
        return result

    X = valid_df[spec.feature_cols].copy()
    y = valid_df[target_col].copy()
    if task_type == "classification" and y.dtype == bool:
        y = y.astype(int)

    if n_groups <= 10:
        splitter: Any = LeaveOneGroupOut()
        result["group_cv_strategy"] = f"LeaveOneGroupOut({spec.group_col})"
    else:
        n_splits = min(5, n_groups)
        splitter = GroupKFold(n_splits=n_splits)
        result["group_cv_strategy"] = f"GroupKFold({n_splits},{spec.group_col})"

    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    for tr_idx, va_idx in splitter.split(X, y, groups):
        y_tr = y.iloc[tr_idx]
        if task_type == "classification" and y_tr.nunique() < 2:
            continue
        fold_pipe = clone(template_pipe)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fold_pipe.fit(X.iloc[tr_idx], y_tr)
            preds = fold_pipe.predict(X.iloc[va_idx])
        y_true_parts.append(y.iloc[va_idx].to_numpy())
        y_pred_parts.append(np.asarray(preds))

    if not y_true_parts:
        return result

    y_all = np.concatenate(y_true_parts)
    p_all = np.concatenate(y_pred_parts)

    if task_type == "regression":
        y_all_f = y_all.astype(float)
        p_all_f = p_all.astype(float)
        result["group_cv_r2"] = float(r2_score(y_all_f, p_all_f)) if len(y_all_f) >= 2 else None
        result["group_cv_rmse"] = float(root_mean_squared_error(y_all_f, p_all_f))
        result["group_cv_mae"] = float(mean_absolute_error(y_all_f, p_all_f))
    else:
        result["group_cv_accuracy"] = float(accuracy_score(y_all, p_all))
        result["group_cv_f1_macro"] = float(
            f1_score(y_all, p_all, average="macro", zero_division=0)
        )
    return result


def _format_metric(val: float | None, fmt: str = ".3f") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return f"{val:{fmt}}"


def _plot_single_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    subtitle: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5.0), dpi=160)
    ax.scatter(y_true, y_pred, alpha=0.82, edgecolors="#1f2937", s=46, c="#2563eb")
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    pad = 0.06 * (hi - lo) if hi > lo else 0.5
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.3, label="y = x")
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("Actual (30% Test Split)")
    ax.set_ylabel("Predicted")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.text(
        0.04,
        0.95,
        subtitle,
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "alpha": 0.9, "edgecolor": "#cbd5e1"},
    )
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_dataset_parity_grid(
    dataset_name: str,
    panel_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    if not panel_records:
        return
    n = len(panel_records)
    ncols = min(3, n)
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.8 * ncols, 4.3 * nrows), dpi=150, squeeze=False
    )
    for idx, rec in enumerate(panel_records):
        ax = axes[idx // ncols][idx % ncols]
        yt = rec["y_true"]
        yp = rec["y_pred"]
        ax.scatter(yt, yp, alpha=0.8, edgecolors="#1f2937", s=34, c="#2563eb")
        lo = float(min(np.min(yt), np.min(yp)))
        hi = float(max(np.max(yt), np.max(yp)))
        pad = 0.06 * (hi - lo) if hi > lo else 0.5
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(rec["target"], fontsize=10, fontweight="bold")
        ax.set_xlabel("Actual", fontsize=8.5)
        ax.set_ylabel("Predicted", fontsize=8.5)
        ax.text(
            0.04,
            0.95,
            rec["subtitle"],
            transform=ax.transAxes,
            va="top",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "alpha": 0.9, "edgecolor": "#cbd5e1"},
        )
        ax.grid(alpha=0.25, linestyle=":")

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(
        f"{dataset_name} — 30% Test-Split Parity Plots",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_all(
    test_size: float = 0.30,
    random_state: int = 42,
    models_dir: Path = MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = outputs_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for old_model in models_dir.glob("*.joblib"):
        old_model.unlink()
    for old_plot in plots_dir.glob("*.png"):
        old_plot.unlink()
    for old_csv in outputs_dir.glob("*.csv"):
        old_csv.unlink()
    for old_json in outputs_dir.glob("*.json"):
        old_json.unlink()

    metrics_rows: list[dict[str, Any]] = []
    registry: dict[str, Any] = {
        "split_policy": {"test_size": test_size, "random_state": random_state},
        "models": {},
    }

    for spec in DATASET_SPECS.values():
        print(f"Processing dataset: {spec.name} ({spec.regime})...", flush=True)
        df = load_dataset(spec)
        pred_records: list[dict[str, Any]] = []
        parity_panels: list[dict[str, Any]] = []

        for target in spec.regression_targets:
            lower_bound = None if target in SIGNED_TARGETS else 0.0
            X_train, X_test, y_train, y_test, test_meta = make_train_test_split(
                df,
                spec,
                target,
                task_type="regression",
                test_size=test_size,
                random_state=random_state,
            )
            n_total = len(X_train) + len(X_test)

            pipe, best_name, best_params, cv_rmse = _select_and_fit_regression(
                X_train, y_train, spec, lower_bound=lower_bound, random_state=random_state
            )
            y_pred = pipe.predict(X_test)

            y_test_arr = y_test.to_numpy(dtype=float)
            test_mae = float(mean_absolute_error(y_test_arr, y_pred))
            test_rmse = float(root_mean_squared_error(y_test_arr, y_pred))
            test_r2 = (
                float(r2_score(y_test_arr, y_pred)) if len(y_test_arr) >= 2 else None
            )

            gcv = _compute_group_cv(df, spec, target, "regression", pipe)

            bundle_filename = f"{spec.name}__{target}.joblib"
            joblib.dump(
                {
                    "pipeline": pipe,
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "regression",
                    "feature_cols": spec.feature_cols,
                    "numeric_features": spec.numeric_features,
                    "categorical_features": spec.categorical_features,
                    "best_model": best_name,
                    "best_params": best_params,
                    "lower_bound": lower_bound,
                    "trained_on": "70% train split",
                },
                models_dir / bundle_filename,
            )

            registry["models"][f"{spec.name}.{target}"] = {
                "bundle_path": f"models/{bundle_filename}",
                "dataset": spec.name,
                "regime": spec.regime,
                "target": target,
                "task_type": "regression",
                "feature_cols": spec.feature_cols,
                "best_model": best_name,
                "best_params": best_params,
                "lower_bound": lower_bound,
                "n_total": n_total,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "test_r2": test_r2,
                "test_rmse": test_rmse,
                "test_mae": test_mae,
                **gcv,
            }

            metrics_rows.append(
                {
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "regression",
                    "n_total": n_total,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "best_model": best_name,
                    "best_params": json.dumps(best_params),
                    "lower_bound": lower_bound,
                    "cv_rmse": cv_rmse,
                    "test_r2": test_r2,
                    "test_rmse": test_rmse,
                    "test_mae": test_mae,
                    "cv_f1_weighted": None,
                    "test_accuracy": None,
                    "test_balanced_accuracy": None,
                    "test_f1_macro": None,
                    "test_f1_weighted": None,
                    "test_roc_auc": None,
                    **gcv,
                }
            )

            for i, (orig_idx, row_meta) in enumerate(test_meta.iterrows()):
                rec: dict[str, Any] = {
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "regression",
                    "row_index": int(orig_idx),
                    "record_id": row_meta[spec.id_col],
                }
                for ctx_col in spec.context_cols:
                    rec[ctx_col] = row_meta.get(ctx_col, np.nan)
                rec.update(
                    {
                        "y_true": float(y_test_arr[i]),
                        "y_pred": float(y_pred[i]),
                        "abs_error": float(abs(y_test_arr[i] - y_pred[i])),
                        "is_correct": None,
                        "best_model": best_name,
                    }
                )
                pred_records.append(rec)

            if len(y_test_arr) >= 2:
                subtitle = (
                    f"{best_name} (n={len(y_test_arr)}/{n_total})\n"
                    f"Test R²={_format_metric(test_r2)} | Group R²={_format_metric(gcv['group_cv_r2'])}\n"
                    f"RMSE={_format_metric(test_rmse, '.4g')} | MAE={_format_metric(test_mae, '.4g')}"
                )
                parity_panels.append(
                    {
                        "target": target,
                        "y_true": y_test_arr,
                        "y_pred": y_pred,
                        "subtitle": subtitle,
                    }
                )
                if (spec.name, target) in HEADLINE_PLOTS:
                    _plot_single_parity(
                        y_test_arr,
                        y_pred,
                        title=f"{spec.regime}: {target}",
                        subtitle=subtitle,
                        out_path=plots_dir / f"{spec.name}_{target}_parity.png",
                    )

        for target in spec.classification_targets:
            X_train, X_test, y_train, y_test, test_meta = make_train_test_split(
                df,
                spec,
                target,
                task_type="classification",
                test_size=test_size,
                random_state=random_state,
            )
            n_total = len(X_train) + len(X_test)

            pipe, best_name, best_params, cv_f1 = _select_and_fit_classification(
                X_train, y_train, spec, random_state=random_state
            )
            y_pred = pipe.predict(X_test)
            y_test_arr = y_test.to_numpy()

            acc = float(accuracy_score(y_test_arr, y_pred))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bal_acc = float(balanced_accuracy_score(y_test_arr, y_pred))
            f1_mac = float(f1_score(y_test_arr, y_pred, average="macro", zero_division=0))
            f1_wgt = float(
                f1_score(y_test_arr, y_pred, average="weighted", zero_division=0)
            )
            roc_auc: float | None = None
            if len(np.unique(y_test_arr)) == 2 and hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(X_test)
                if probs.shape[1] == 2:
                    roc_auc = float(roc_auc_score(y_test_arr, probs[:, 1]))

            gcv = _compute_group_cv(df, spec, target, "classification", pipe)

            bundle_filename = f"{spec.name}__{target}.joblib"
            joblib.dump(
                {
                    "pipeline": pipe,
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "classification",
                    "feature_cols": spec.feature_cols,
                    "numeric_features": spec.numeric_features,
                    "categorical_features": spec.categorical_features,
                    "best_model": best_name,
                    "best_params": best_params,
                    "lower_bound": None,
                    "trained_on": "70% train split",
                },
                models_dir / bundle_filename,
            )

            registry["models"][f"{spec.name}.{target}"] = {
                "bundle_path": f"models/{bundle_filename}",
                "dataset": spec.name,
                "regime": spec.regime,
                "target": target,
                "task_type": "classification",
                "feature_cols": spec.feature_cols,
                "best_model": best_name,
                "best_params": best_params,
                "lower_bound": None,
                "n_total": n_total,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "test_accuracy": acc,
                "test_balanced_accuracy": bal_acc,
                "test_f1_macro": f1_mac,
                "test_roc_auc": roc_auc,
                **gcv,
            }

            metrics_rows.append(
                {
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "classification",
                    "n_total": n_total,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "best_model": best_name,
                    "best_params": json.dumps(best_params),
                    "lower_bound": None,
                    "cv_rmse": None,
                    "test_r2": None,
                    "test_rmse": None,
                    "test_mae": None,
                    "cv_f1_weighted": cv_f1,
                    "test_accuracy": acc,
                    "test_balanced_accuracy": bal_acc,
                    "test_f1_macro": f1_mac,
                    "test_f1_weighted": f1_wgt,
                    "test_roc_auc": roc_auc,
                    **gcv,
                }
            )

            for i, (orig_idx, row_meta) in enumerate(test_meta.iterrows()):
                rec = {
                    "dataset": spec.name,
                    "regime": spec.regime,
                    "target": target,
                    "task_type": "classification",
                    "row_index": int(orig_idx),
                    "record_id": row_meta[spec.id_col],
                }
                for ctx_col in spec.context_cols:
                    rec[ctx_col] = row_meta.get(ctx_col, np.nan)
                rec.update(
                    {
                        "y_true": y_test_arr[i],
                        "y_pred": y_pred[i],
                        "abs_error": None,
                        "is_correct": bool(y_test_arr[i] == y_pred[i]),
                        "best_model": best_name,
                    }
                )
                pred_records.append(rec)

        pd.DataFrame(pred_records).to_csv(
            outputs_dir / spec.predictions_filename, index=False
        )
        _plot_dataset_parity_grid(
            spec.regime,
            parity_panels,
            plots_dir / f"{spec.name}_parity_grid.png",
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(outputs_dir / "metrics_summary.csv", index=False)

    json_records = json.loads(metrics_df.to_json(orient="records"))
    with open(outputs_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=2)

    with open(models_dir / "registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    return metrics_rows, registry
