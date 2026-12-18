from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from predict import predict_properties
from src.featurizer import SIGNED_TARGETS

ROOT_DIR = Path(__file__).resolve().parent.parent


def _assert_all_predictions_valid(regimes: dict) -> None:
    assert len(regimes) > 0
    for regime_name, preds in regimes.items():
        assert len(preds) > 0, f"Empty regime predictions: {regime_name}"
        for target, info in preds.items():
            val = info["value"]
            if "probabilities" in info:
                probs = info["probabilities"]
                assert len(probs) >= 2, f"Invalid probabilities for {target}: {probs}"
                for p in probs.values():
                    assert 0.0 <= p <= 1.0
                assert sum(probs.values()) == pytest.approx(1.0, abs=1e-2)
                assert isinstance(val, (bool, str))
            else:
                assert isinstance(val, (int, float))
                assert math.isfinite(val), f"Non-finite prediction for {regime_name}.{target}: {val}"
                if target not in SIGNED_TARGETS:
                    assert val >= 0.0, f"Negative physical prediction for {regime_name}.{target}: {val}"


@pytest.mark.parametrize("temperature_K", [298.15, 973.0, 1273.0, 2000.0])
def test_znfe2o4_api_varying_temperatures(temperature_K: float) -> None:
    res = predict_properties(compound="ZnFe2O4", temperature_K=temperature_K, pressure_GPa=0.0)
    assert res["compound"] == "ZnFe2O4"
    assert set(res["regimes"].keys()) == {
        "znfe2o4_experimental_synthesis",
        "znfe2o4_experimental_tp_structural",
    }
    assert len(res["regimes"]["znfe2o4_experimental_synthesis"]) == 3
    assert len(res["regimes"]["znfe2o4_experimental_tp_structural"]) == 3
    _assert_all_predictions_valid(res["regimes"])


def test_znfe2o4_pressure_physical_trends() -> None:
    p0 = predict_properties(compound="ZnFe2O4", temperature_K=298.15, pressure_GPa=0.0)
    p10 = predict_properties(compound="ZnFe2O4", temperature_K=298.15, pressure_GPa=10.0)
    p20 = predict_properties(compound="ZnFe2O4", temperature_K=298.15, pressure_GPa=20.0)

    tp0 = p0["regimes"]["znfe2o4_experimental_tp_structural"]
    tp10 = p10["regimes"]["znfe2o4_experimental_tp_structural"]
    tp20 = p20["regimes"]["znfe2o4_experimental_tp_structural"]

    _assert_all_predictions_valid(p0["regimes"])
    _assert_all_predictions_valid(p10["regimes"])
    _assert_all_predictions_valid(p20["regimes"])

    assert tp0["a_angstrom"]["value"] > tp10["a_angstrom"]["value"] > tp20["a_angstrom"]["value"]
    assert (
        tp0["unit_cell_volume_A3"]["value"]
        > tp10["unit_cell_volume_A3"]["value"]
        > tp20["unit_cell_volume_A3"]["value"]
    )
    assert (
        tp0["xray_density_g_cm3"]["value"]
        < tp10["xray_density_g_cm3"]["value"]
        < tp20["xray_density_g_cm3"]["value"]
    )


def test_znfe2o4_microwave_hydrothermal_autogenous_pressure() -> None:
    res = predict_properties(
        compound="ZnFe2O4",
        temperature_K=453.15,
        time_min=30.0,
        microwave_power_kW=0.8,
        method="Microwave_Hydrothermal",
    )
    assert res["inputs"]["pressure_regime"] == "autogenous_hydrothermal"
    assert res["inputs"]["pressure_MPa"] is None
    _assert_all_predictions_valid(res["regimes"])


@pytest.mark.parametrize("metal", ["Zn", "Co", "Mg", "Mn", "Ni", "Fe"])
def test_afe2o4_api_seen_metals(metal: str) -> None:
    res = predict_properties(compound="AFe2O4", metal=metal, temperature_K=873.0, pressure_GPa=0.0)
    assert res["compound"] == f"{metal}Fe2O4"
    assert res["A_element"] == metal
    assert set(res["regimes"].keys()) == {
        "afe2o4_dft_0K_0GPa",
        "afe2o4_experimental_tp_structural",
        "afe2o4_experimental_tp_cubic",
        "afe2o4_experimental_synthesis",
    }
    assert len(res["regimes"]["afe2o4_dft_0K_0GPa"]) == 10
    assert len(res["regimes"]["afe2o4_experimental_tp_structural"]) == 2
    assert len(res["regimes"]["afe2o4_experimental_tp_cubic"]) == 2
    assert len(res["regimes"]["afe2o4_experimental_synthesis"]) == 6
    _assert_all_predictions_valid(res["regimes"])


@pytest.mark.parametrize("metal", ["Cr", "Zr", "Bi"])
def test_afe2o4_api_unseen_metals(metal: str) -> None:
    res = predict_properties(
        compound="AFe2O4",
        metal=metal,
        temperature_K=1500.0,
        pressure_GPa=25.0,
        crystal_system="Orthorhombic",
    )
    assert res["compound"] == f"{metal}Fe2O4"
    assert res["A_element"] == metal
    assert set(res["regimes"].keys()) == {
        "afe2o4_dft_0K_0GPa",
        "afe2o4_experimental_tp_structural",
        "afe2o4_experimental_synthesis",
    }
    _assert_all_predictions_valid(res["regimes"])


def test_predict_api_defaults_and_error_edge_cases() -> None:
    default_res = predict_properties()
    assert default_res["compound"] == "ZnFe2O4"

    inferred_res = predict_properties(metal="Cr")
    assert inferred_res["compound"] == "CrFe2O4"

    with pytest.raises(ValueError):
        predict_properties(compound="AFe2O4", metal=None)

    with pytest.raises(ValueError):
        predict_properties(compound="Co3O4")

    for bad_metal in ["O", "Cl", "He", "Xx", ""]:
        with pytest.raises(ValueError):
            predict_properties(compound="AFe2O4", metal=bad_metal)


@pytest.mark.parametrize(
    "cli_args,expected_compound",
    [
        (["--compound", "ZnFe2O4", "--temperature", "973", "--pressure-gpa", "10.0", "--json"], "ZnFe2O4"),
        (["--compound", "AFe2O4", "--metal", "Co", "--temperature", "873", "--json"], "CoFe2O4"),
        (["--compound", "AFe2O4", "--metal", "Cr", "--temperature", "873", "--json"], "CrFe2O4"),
        (["--metal", "Zr", "--json"], "ZrFe2O4"),
        (["--json"], "ZnFe2O4"),
    ],
)
def test_predict_cli_json_end_to_end(cli_args: list[str], expected_compound: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "predict.py"), *cli_args],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["compound"] == expected_compound
    _assert_all_predictions_valid(payload["regimes"])


def test_predict_cli_human_report_and_invalid_metal() -> None:
    ok_proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "predict.py"), "--compound", "AFe2O4", "--metal", "Bi"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Predictions for BiFe2O4" in ok_proc.stdout
    assert "afe2o4_dft_0K_0GPa" in ok_proc.stdout

    bad_proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "predict.py"), "--compound", "AFe2O4", "--metal", "O"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
