from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.featurizer import featurize_metal

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"

BOOLEAN_CLASS_TARGETS = {"is_stable", "is_gap_direct", "is_metal_dft", "is_magnetic"}


@lru_cache(maxsize=4)
def _load_registry(models_dir: str) -> dict[str, Any]:
    reg_path = Path(models_dir) / "registry.json"
    if not reg_path.exists():
        raise FileNotFoundError(
            f"Model registry not found at {reg_path}. Run train_models.py first."
        )
    with open(reg_path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=64)
def _load_bundle(bundle_path: str) -> dict[str, Any]:
    return joblib.load(bundle_path)


def _resolve_pressures(
    pressure_gpa: float | None, pressure_mpa: float | None
) -> tuple[float, float]:
    if pressure_gpa is not None and pressure_mpa is None:
        p_gpa = float(pressure_gpa)
        p_mpa = 0.101325 if abs(p_gpa) < 1e-6 else p_gpa * 1000.0
        return p_gpa, p_mpa
    if pressure_mpa is not None and pressure_gpa is None:
        p_mpa = float(pressure_mpa)
        p_gpa = 0.0 if abs(p_mpa - 0.101325) < 1e-4 else p_mpa / 1000.0
        return p_gpa, p_mpa
    if pressure_gpa is None and pressure_mpa is None:
        return 0.0, 0.101325
    return float(pressure_gpa), float(pressure_mpa)


def _predict_dataset_models(
    dataset_name: str,
    input_row: dict[str, Any],
    models_dir: Path,
) -> dict[str, Any]:
    registry = _load_registry(str(models_dir.resolve()))
    results: dict[str, Any] = {}

    for key, meta in registry["models"].items():
        if meta["dataset"] != dataset_name:
            continue
        bundle = _load_bundle(str((ROOT_DIR / meta["bundle_path"]).resolve()))
        pipe = bundle["pipeline"]
        feature_cols: list[str] = bundle["feature_cols"]
        categorical_cols: set[str] = set(bundle.get("categorical_features", []))

        row_dict: dict[str, Any] = {}
        for col in feature_cols:
            val = input_row.get(col, np.nan)
            if col in categorical_cols and val is not None and not (
                isinstance(val, float) and np.isnan(val)
            ):
                val = str(val)
            row_dict[col] = val

        X_df = pd.DataFrame([row_dict])[feature_cols]
        pred_raw = pipe.predict(X_df)[0]
        target = meta["target"]

        entry: dict[str, Any] = {
            "model": meta["best_model"],
            "n_total": meta["n_total"],
        }

        if meta["task_type"] == "regression":
            val_f = float(pred_raw)
            lower_bound = meta.get("lower_bound")
            if lower_bound is not None:
                val_f = max(val_f, float(lower_bound))
            entry["value"] = round(val_f, 5)
            entry["lower_bound"] = lower_bound
            entry["test_r2"] = meta.get("test_r2")
            entry["test_rmse"] = meta.get("test_rmse")
            entry["group_cv_r2"] = meta.get("group_cv_r2")
        else:
            if target in BOOLEAN_CLASS_TARGETS:
                entry["value"] = bool(int(pred_raw))
            else:
                entry["value"] = str(pred_raw)
            if hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(X_df)[0]
                classes = pipe.classes_
                if target in BOOLEAN_CLASS_TARGETS:
                    prob_map = {str(bool(int(c))): round(float(p), 4) for c, p in zip(classes, probs)}
                else:
                    prob_map = {str(c): round(float(p), 4) for c, p in zip(classes, probs)}
                entry["probabilities"] = prob_map
            entry["test_accuracy"] = meta.get("test_accuracy")
            entry["test_f1_macro"] = meta.get("test_f1_macro")
            entry["group_cv_accuracy"] = meta.get("group_cv_accuracy")

        results[target] = entry

    return results


def predict_properties(
    compound: str | None = None,
    metal: str | None = None,
    temperature_K: float = 298.15,
    pressure_GPa: float | None = None,
    pressure_MPa: float | None = None,
    time_min: float | None = None,
    microwave_power_kW: float = 0.0,
    method: str = "Conventional_Solid_State",
    crystal_system: str = "Cubic",
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    p_gpa, p_mpa = _resolve_pressures(pressure_GPa, pressure_MPa)

    if compound is not None:
        comp_norm = compound.strip().lower()
    elif metal is not None:
        comp_norm = "afe2o4"
    else:
        comp_norm = "znfe2o4"

    if comp_norm == "znfe2o4":
        is_hydro = (
            method == "Microwave_Hydrothermal"
            and pressure_GPa is None
            and pressure_MPa is None
        )
        synth_p_mpa = np.nan if is_hydro else p_mpa
        pressure_regime = "autogenous_hydrothermal" if is_hydro else "ambient"

        synth_inputs = {
            "temperature_K": float(temperature_K),
            "time_min": float(time_min) if time_min is not None else np.nan,
            "microwave_power_kW": float(microwave_power_kW),
            "pressure_MPa": synth_p_mpa,
            "synthesis_method": method,
            "pressure_regime": pressure_regime,
        }
        tp_inputs = {
            "temperature_K": float(temperature_K),
            "pressure_GPa": p_gpa,
        }
        return {
            "compound": "ZnFe2O4",
            "inputs": {
                "temperature_K": float(temperature_K),
                "pressure_GPa": p_gpa,
                "pressure_MPa": None if is_hydro else p_mpa,
                "pressure_regime": pressure_regime,
                "time_min": time_min,
                "microwave_power_kW": float(microwave_power_kW),
                "synthesis_method": method,
            },
            "regimes": {
                "znfe2o4_experimental_synthesis": _predict_dataset_models(
                    "znfe2o4", synth_inputs, models_dir
                ),
                "znfe2o4_experimental_tp_structural": _predict_dataset_models(
                    "znfe2o4_tp", tp_inputs, models_dir
                ),
            },
        }

    if comp_norm == "afe2o4":
        if not metal:
            raise ValueError("A metal symbol (e.g., 'Co', 'Zn', 'Cr') is required for AFe2O4 predictions.")
        elem_desc = featurize_metal(metal)
        formula = f"{elem_desc['A_element']}Fe2O4"

        dft_inputs = {
            **elem_desc,
            "temperature_K": 0.0,
            "pressure_GPa": 0.0,
            "crystal_system": crystal_system,
        }
        tp_inputs = {
            **elem_desc,
            "temperature_K": float(temperature_K),
            "pressure_GPa": p_gpa,
            "crystal_system": crystal_system,
        }
        exp_inputs = {
            **elem_desc,
            "temperature_K": float(temperature_K),
            "time_min": float(time_min) if time_min is not None else np.nan,
            "pressure_MPa": p_mpa,
            "synthesis_method": method,
        }

        regimes: dict[str, Any] = {
            "afe2o4_dft_0K_0GPa": _predict_dataset_models(
                "afe2o4_dft", dft_inputs, models_dir
            ),
            "afe2o4_experimental_tp_structural": _predict_dataset_models(
                "afe2o4_tp", tp_inputs, models_dir
            ),
        }
        if crystal_system.strip().lower() == "cubic":
            regimes["afe2o4_experimental_tp_cubic"] = _predict_dataset_models(
                "afe2o4_tp_cubic", tp_inputs, models_dir
            )
        regimes["afe2o4_experimental_synthesis"] = _predict_dataset_models(
            "afe2o4_exp", exp_inputs, models_dir
        )

        return {
            "compound": formula,
            "A_element": elem_desc["A_element"],
            "elemental_descriptors": elem_desc,
            "inputs": {
                "temperature_K": float(temperature_K),
                "pressure_GPa": p_gpa,
                "pressure_MPa": p_mpa,
                "time_min": time_min,
                "synthesis_method": method,
                "crystal_system": crystal_system,
            },
            "regimes": regimes,
        }

    raise ValueError(f"Unsupported compound '{compound}'. Use 'ZnFe2O4' or 'AFe2O4'.")


def _print_report(output: dict[str, Any]) -> None:
    print(f"=== Predictions for {output['compound']} ===")
    print("Inputs:", json.dumps(output["inputs"], indent=2))
    if "elemental_descriptors" in output:
        ed = output["elemental_descriptors"]
        print(
            f"Metal A={ed['A_element']} (Z={ed['A_atomic_number']}, "
            f"cat={ed['A_category']}, X={ed['A_electronegativity']}, "
            f"r={ed['A_atomic_radius_A']} A, d_e={ed['A_d_electrons']})"
        )
    for regime_name, preds in output["regimes"].items():
        print(f"\n--- Regime: {regime_name} ---")
        for target, info in preds.items():
            val = info["value"]
            if "probabilities" in info:
                print(
                    f"  {target:32s}: {str(val):10s} "
                    f"(model={info['model']}, probs={info['probabilities']})"
                )
            else:
                r2 = info.get("test_r2")
                gr2 = info.get("group_cv_r2")
                r2_s = f"{r2:.3f}" if r2 is not None else "N/A"
                gr2_s = f"{gr2:.3f}" if gr2 is not None else "N/A"
                print(
                    f"  {target:32s}: {val:12.5g} "
                    f"(model={info['model']}, test_R2={r2_s}, group_R2={gr2_s})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict ZnFe2O4 and AFe2O4 properties using trained ML models."
    )
    parser.add_argument("--compound", choices=["ZnFe2O4", "AFe2O4"], default=None, help="Target compound mode")
    parser.add_argument("--metal", type=str, default=None, help="Metal symbol A for AFe2O4 (e.g. Co, Zn, Cr, Sr)")
    parser.add_argument("--temperature", type=float, default=298.15, help="Temperature in K (default: 298.15)")
    parser.add_argument("--pressure-gpa", type=float, default=None, help="Pressure in GPa")
    parser.add_argument("--pressure-mpa", type=float, default=None, help="Pressure in MPa")
    parser.add_argument("--time-min", type=float, default=None, help="Synthesis duration in minutes")
    parser.add_argument("--microwave-power-kw", type=float, default=0.0, help="Microwave power in kW (ZnFe2O4)")
    parser.add_argument("--method", type=str, default="Conventional_Solid_State", help="Synthesis method")
    parser.add_argument("--crystal-system", type=str, default="Cubic", help="Crystal system for AFe2O4 (default: Cubic)")
    parser.add_argument("--json", action="store_true", help="Print output as JSON")
    args = parser.parse_args()

    result = predict_properties(
        compound=args.compound,
        metal=args.metal,
        temperature_K=args.temperature,
        pressure_GPa=args.pressure_gpa,
        pressure_MPa=args.pressure_mpa,
        time_min=args.time_min,
        microwave_power_kW=args.microwave_power_kw,
        method=args.method,
        crystal_system=args.crystal_system,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_report(result)


if __name__ == "__main__":
    main()
