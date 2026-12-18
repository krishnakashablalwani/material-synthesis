from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split

from src.featurizer import DATASET_SPECS, SIGNED_TARGETS, load_dataset, make_train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

POST_HOC_OR_METADATA_COLS = {
    "sample_id",
    "cod_id",
    "material_id",
    "formula",
    "canonical_formula",
    "space_group",
    "space_group_number",
    "a_conv_angstrom",
    "b_conv_angstrom",
    "c_conv_angstrom",
    "alpha_conv_deg",
    "beta_conv_deg",
    "gamma_conv_deg",
    "volume_conv_A3",
    "a_prim_angstrom",
    "volume_per_atom_A3",
    "volume_per_formula_A3",
    "nsites_prim",
    "has_icsd_entry",
    "icsd_count",
    "theoretical",
    "data_regime",
    "source",
    "source_citation",
    "source_doi",
    "doi",
    "authors",
    "title",
    "year",
    "notes",
    "band_gap_type",
    "Z_formula_units",
    "temperature_reported_K",
    "is_ambient_temp_assumed",
    "is_ambient_pressure_assumed",
    "alpha_deg",
    "beta_deg",
    "gamma_deg",
}


def test_registry_and_metrics_cover_all_26_targets() -> None:
    registry = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))
    metrics_df = pd.read_csv(OUTPUTS_DIR / "metrics_summary.csv")
    metrics_json = json.loads((OUTPUTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))

    expected_keys = {
        f"{spec.name}.{target}"
        for spec in DATASET_SPECS.values()
        for target in (spec.regression_targets + spec.classification_targets)
    }
    assert len(expected_keys) == 26
    assert set(registry["models"].keys()) == expected_keys
    assert len(metrics_df) == 26
    assert len(metrics_json) == 26
    assert registry["split_policy"] == {"test_size": 0.3, "random_state": 42}

    csv_keys = {f"{r['dataset']}.{r['target']}" for _, r in metrics_df.iterrows()}
    json_keys = {f"{r['dataset']}.{r['target']}" for r in metrics_json}
    assert csv_keys == expected_keys
    assert json_keys == expected_keys


def test_all_26_joblib_bundles_exist_load_and_have_no_leakage() -> None:
    registry = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))
    joblib_files = list(MODELS_DIR.glob("*.joblib"))
    assert len(joblib_files) == 26

    all_targets = {
        t
        for spec in DATASET_SPECS.values()
        for t in (spec.regression_targets + spec.classification_targets)
    }

    for key, meta in registry["models"].items():
        bundle_path = ROOT_DIR / meta["bundle_path"]
        assert bundle_path.is_file(), f"Missing joblib bundle: {bundle_path}"
        bundle = joblib.load(bundle_path)
        spec = DATASET_SPECS[meta["dataset"]]

        assert bundle["dataset"] == spec.name
        assert bundle["target"] == meta["target"]
        assert bundle["trained_on"] == "70% train split"
        assert bundle["feature_cols"] == spec.feature_cols
        assert meta["feature_cols"] == spec.feature_cols
        assert meta["n_total"] > 5

        if meta["task_type"] == "regression":
            expected_lb = None if meta["target"] in SIGNED_TARGETS else 0.0
            assert meta["lower_bound"] == expected_lb
            assert bundle["lower_bound"] == expected_lb
            assert meta["test_r2"] > 0.0, f"Expected positive test_r2 for {key}, got {meta['test_r2']}"

        assert meta["group_cv_col"] == spec.group_col
        assert meta["n_groups"] >= 3

        feature_set = set(bundle["feature_cols"])
        assert spec.id_col not in feature_set
        assert feature_set.isdisjoint(all_targets), (
            f"Target column leaked into features for {key}: {feature_set & all_targets}"
        )
        assert feature_set.isdisjoint(POST_HOC_OR_METADATA_COLS), (
            f"Post-hoc/metadata column leaked into features for {key}: "
            f"{feature_set & POST_HOC_OR_METADATA_COLS}"
        )


def test_dft_and_experimental_regimes_are_strictly_separated() -> None:
    regimes = {spec.name: spec.regime for spec in DATASET_SPECS.values()}
    assert len(set(regimes.values())) == len(DATASET_SPECS) == 6
    assert regimes["afe2o4_dft"] == "AFe2O4_DFT"

    dft_df = load_dataset(DATASET_SPECS["afe2o4_dft"])
    assert (dft_df["temperature_K"] == 0.0).all()
    assert (dft_df["pressure_GPa"] == 0.0).all()
    assert (dft_df["data_regime"] == "DFT_GGA_GGA+U").all()
    assert (MODELS_DIR / "afe2o4_dft__band_gap_eV.joblib").is_file()
    assert (MODELS_DIR / "afe2o4_exp__band_gap_eV.joblib").is_file()
    assert (MODELS_DIR / "afe2o4_tp__volume_per_formula_A3.joblib").is_file()
    assert (MODELS_DIR / "afe2o4_tp_cubic__a_angstrom.joblib").is_file()

    pred_files = [spec.predictions_filename for spec in DATASET_SPECS.values()]
    assert len(set(pred_files)) == 6


def test_70_30_split_integrity_group_cv_and_saved_predictions() -> None:
    registry = json.loads((MODELS_DIR / "registry.json").read_text(encoding="utf-8"))
    metrics_df = pd.read_csv(OUTPUTS_DIR / "metrics_summary.csv")
    metrics_by_key = {
        f"{row['dataset']}.{row['target']}": row for _, row in metrics_df.iterrows()
    }

    for spec in DATASET_SPECS.values():
        df = load_dataset(spec)
        pred_csv = pd.read_csv(OUTPUTS_DIR / spec.predictions_filename)

        for task_type, targets in [
            ("regression", spec.regression_targets),
            ("classification", spec.classification_targets),
        ]:
            for target in targets:
                key = f"{spec.name}.{target}"
                reg = registry["models"][key]
                mrow = metrics_by_key[key]

                valid_df = df.loc[df[target].notna()].copy()
                X_train, X_test, y_train, y_test, _ = make_train_test_split(
                    df, spec, target, task_type=task_type, test_size=0.30, random_state=42
                )

                assert len(X_train) + len(X_test) == len(valid_df)
                assert set(X_train.index).isdisjoint(set(X_test.index))
                assert reg["n_total"] == len(valid_df)
                assert reg["n_train"] == len(X_train) == int(mrow["n_train"])
                assert reg["n_test"] == len(X_test) == int(mrow["n_test"])

                strat = None
                if task_type == "classification":
                    y_s = valid_df[target].astype(int) if valid_df[target].dtype == bool else valid_df[target]
                    counts = y_s.value_counts()
                    if len(counts) >= 2 and int(counts.min()) >= 2:
                        strat = y_s
                _, X_test_ref = train_test_split(
                    valid_df[spec.feature_cols],
                    test_size=0.30,
                    random_state=42,
                    stratify=strat,
                )
                assert list(X_test.index) == list(X_test_ref.index)

                bundle = joblib.load(ROOT_DIR / reg["bundle_path"])
                pipe = bundle["pipeline"]
                y_pred_live = pipe.predict(X_test)

                sub_pred = pred_csv[pred_csv["target"] == target]
                assert len(sub_pred) == len(X_test)
                assert list(sub_pred["row_index"]) == list(X_test.index)

                if task_type == "regression":
                    y_true_arr = y_test.to_numpy(dtype=float)
                    if target not in SIGNED_TARGETS:
                        assert np.all(y_pred_live >= 0.0)
                    np.testing.assert_allclose(
                        y_pred_live,
                        sub_pred["y_pred"].to_numpy(dtype=float),
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    np.testing.assert_allclose(
                        y_true_arr,
                        sub_pred["y_true"].to_numpy(dtype=float),
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    mae = float(mean_absolute_error(y_true_arr, y_pred_live))
                    rmse = float(root_mean_squared_error(y_true_arr, y_pred_live))
                    assert mae == pytest.approx(reg["test_mae"], rel=1e-9, abs=1e-9)
                    assert rmse == pytest.approx(reg["test_rmse"], rel=1e-9, abs=1e-9)
                    assert mae == pytest.approx(float(mrow["test_mae"]), rel=1e-9, abs=1e-9)
                    assert rmse == pytest.approx(float(mrow["test_rmse"]), rel=1e-9, abs=1e-9)
                    assert reg["group_cv_rmse"] == pytest.approx(float(mrow["group_cv_rmse"]), rel=1e-9)
                    if len(y_true_arr) >= 2:
                        r2 = float(r2_score(y_true_arr, y_pred_live))
                        assert r2 == pytest.approx(reg["test_r2"], rel=1e-9, abs=1e-9)
                        assert r2 == pytest.approx(float(mrow["test_r2"]), rel=1e-9, abs=1e-9)
                else:
                    y_true_arr = y_test.to_numpy()
                    assert list(map(str, y_pred_live)) == list(map(str, sub_pred["y_pred"]))
                    acc = float(accuracy_score(y_true_arr, y_pred_live))
                    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_live))
                    f1_mac = float(f1_score(y_true_arr, y_pred_live, average="macro", zero_division=0))
                    assert acc == pytest.approx(reg["test_accuracy"], rel=1e-9)
                    assert bal_acc == pytest.approx(reg["test_balanced_accuracy"], rel=1e-9)
                    assert f1_mac == pytest.approx(reg["test_f1_macro"], rel=1e-9)
                    assert acc == pytest.approx(float(mrow["test_accuracy"]), rel=1e-9)
                    assert reg["group_cv_accuracy"] == pytest.approx(float(mrow["group_cv_accuracy"]), rel=1e-9)
                    if len(np.unique(y_true_arr)) == 2:
                        probs = pipe.predict_proba(X_test)[:, 1]
                        auc = float(roc_auc_score(y_true_arr, probs))
                        assert auc == pytest.approx(reg["test_roc_auc"], rel=1e-9)
