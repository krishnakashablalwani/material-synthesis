from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import Element
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ELEMENTAL_NUMERIC_COLS = [
    "A_atomic_number",
    "A_atomic_mass",
    "A_group",
    "A_row",
    "A_electronegativity",
    "A_atomic_radius_A",
    "A_mendeleev_no",
    "A_ionization_energy_eV",
    "A_d_electrons",
]

ELEMENTAL_CAT_COLS = [
    "A_category",
    "A_is_transition_metal",
]

ELEMENTAL_FEATURE_COLS = ELEMENTAL_CAT_COLS + ELEMENTAL_NUMERIC_COLS

SIGNED_TARGETS = {"formation_energy_eV_atom"}


def _resolve_element_category(el: Element) -> str:
    if el.is_alkali:
        return "alkali"
    if el.is_alkaline:
        return "alkaline_earth"
    if el.is_transition_metal:
        return "transition_metal"
    if el.is_post_transition_metal:
        return "post_transition_metal"
    if el.is_lanthanoid:
        return "lanthanide"
    if el.is_actinoid:
        return "actinide"
    if el.is_metalloid:
        return "metalloid"
    return "other"


def featurize_metal(symbol: str) -> dict[str, Any]:
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Metal symbol must be a non-empty string.")
    clean_symbol = symbol.strip().capitalize()
    el = Element(clean_symbol)
    if not el.is_metal:
        raise ValueError(f"Element '{clean_symbol}' is not classified as a metal by pymatgen.")

    try:
        d_electrons: int | float = sum(
            count for _, orb_l, count in el.full_electronic_structure if orb_l == "d"
        )
    except (KeyError, ValueError):
        d_electrons = np.nan
    atomic_mass = float(el.atomic_mass) if el.atomic_mass is not None else np.nan
    electronegativity = float(el.X) if el.X is not None and not np.isnan(el.X) else np.nan
    atomic_radius = (
        float(el.atomic_radius) if el.atomic_radius is not None else np.nan
    )
    mendeleev_no = int(el.mendeleev_no) if el.mendeleev_no is not None else np.nan
    ionization_energy = (
        round(float(el.ionization_energy), 4)
        if el.ionization_energy is not None
        else np.nan
    )

    return {
        "A_element": el.symbol,
        "A_is_metal": bool(el.is_metal),
        "A_category": _resolve_element_category(el),
        "A_is_transition_metal": bool(el.is_transition_metal),
        "A_atomic_number": int(el.Z),
        "A_atomic_mass": round(atomic_mass, 4) if not np.isnan(atomic_mass) else np.nan,
        "A_group": int(el.group),
        "A_row": int(el.row),
        "A_electronegativity": electronegativity,
        "A_atomic_radius_A": atomic_radius,
        "A_mendeleev_no": mendeleev_no,
        "A_ionization_energy_eV": ionization_energy,
        "A_d_electrons": int(d_electrons) if not np.isnan(d_electrons) else np.nan,
    }


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    regime: str
    csv_filename: str
    predictions_filename: str
    id_col: str
    group_col: str
    numeric_features: list[str]
    categorical_features: list[str]
    regression_targets: list[str]
    classification_targets: list[str]
    context_cols: list[str]
    require_valid_cols: tuple[str, ...] = field(default_factory=tuple)
    filter_col: str | None = None
    filter_value: str | None = None

    @property
    def feature_cols(self) -> list[str]:
        return self.numeric_features + self.categorical_features


DATASET_SPECS: dict[str, DatasetSpec] = {
    "znfe2o4": DatasetSpec(
        name="znfe2o4",
        regime="ZnFe2O4_Experimental_Synthesis",
        csv_filename="znfe2o4_dataset.csv",
        predictions_filename="znfe2o4_test_predictions.csv",
        id_col="sample_id",
        group_col="source_doi",
        numeric_features=[
            "temperature_K",
            "time_min",
            "microwave_power_kW",
            "pressure_MPa",
        ],
        categorical_features=[
            "synthesis_method",
            "pressure_regime",
        ],
        regression_targets=[
            "crystallite_size_nm",
            "band_gap_direct_eV",
            "band_gap_indirect_eV",
        ],
        classification_targets=[],
        context_cols=["synthesis_method", "temperature_K", "time_min", "microwave_power_kW", "pressure_MPa"],
    ),
    "znfe2o4_tp": DatasetSpec(
        name="znfe2o4_tp",
        regime="ZnFe2O4_Experimental_TP",
        csv_filename="znfe2o4_tp_structural.csv",
        predictions_filename="znfe2o4_tp_test_predictions.csv",
        id_col="cod_id",
        group_col="doi",
        numeric_features=[
            "temperature_K",
            "pressure_GPa",
        ],
        categorical_features=[],
        regression_targets=[
            "a_angstrom",
            "unit_cell_volume_A3",
            "xray_density_g_cm3",
        ],
        classification_targets=[],
        context_cols=["temperature_K", "pressure_GPa"],
    ),
    "afe2o4_dft": DatasetSpec(
        name="afe2o4_dft",
        regime="AFe2O4_DFT",
        csv_filename="afe2o4_dataset.csv",
        predictions_filename="afe2o4_dft_test_predictions.csv",
        id_col="material_id",
        group_col="A_element",
        numeric_features=ELEMENTAL_NUMERIC_COLS + ["temperature_K", "pressure_GPa"],
        categorical_features=ELEMENTAL_CAT_COLS + ["crystal_system"],
        regression_targets=[
            "formation_energy_eV_atom",
            "band_gap_eV",
            "density_g_cm3",
            "a_conv_angstrom",
            "volume_per_atom_A3",
        ],
        classification_targets=[
            "is_stable",
            "is_gap_direct",
            "is_metal_dft",
            "is_magnetic",
            "ordering",
        ],
        context_cols=["A_element", "crystal_system", "temperature_K", "pressure_GPa"],
    ),
    "afe2o4_tp": DatasetSpec(
        name="afe2o4_tp",
        regime="AFe2O4_Experimental_TP",
        csv_filename="afe2o4_experimental_tp.csv",
        predictions_filename="afe2o4_tp_test_predictions.csv",
        id_col="cod_id",
        group_col="A_element",
        numeric_features=ELEMENTAL_NUMERIC_COLS + ["temperature_K", "pressure_GPa"],
        categorical_features=ELEMENTAL_CAT_COLS + ["crystal_system"],
        regression_targets=[
            "volume_per_formula_A3",
            "xray_density_g_cm3",
        ],
        classification_targets=[],
        context_cols=["A_element", "crystal_system", "temperature_K", "pressure_GPa"],
        require_valid_cols=("Z_formula_units", "xray_density_g_cm3"),
    ),
    "afe2o4_tp_cubic": DatasetSpec(
        name="afe2o4_tp_cubic",
        regime="AFe2O4_Experimental_TP_Cubic",
        csv_filename="afe2o4_experimental_tp.csv",
        predictions_filename="afe2o4_tp_cubic_test_predictions.csv",
        id_col="cod_id",
        group_col="A_element",
        numeric_features=ELEMENTAL_NUMERIC_COLS + ["temperature_K", "pressure_GPa"],
        categorical_features=ELEMENTAL_CAT_COLS,
        regression_targets=[
            "a_angstrom",
            "unit_cell_volume_A3",
        ],
        classification_targets=[],
        context_cols=["A_element", "crystal_system", "temperature_K", "pressure_GPa"],
        require_valid_cols=("Z_formula_units", "xray_density_g_cm3"),
        filter_col="crystal_system",
        filter_value="Cubic",
    ),
    "afe2o4_exp": DatasetSpec(
        name="afe2o4_exp",
        regime="AFe2O4_Experimental_Synthesis",
        csv_filename="afe2o4_experimental_properties.csv",
        predictions_filename="afe2o4_exp_test_predictions.csv",
        id_col="sample_id",
        group_col="A_element",
        numeric_features=ELEMENTAL_NUMERIC_COLS
        + ["temperature_K", "time_min", "pressure_MPa"],
        categorical_features=ELEMENTAL_CAT_COLS + ["synthesis_method"],
        regression_targets=[
            "band_gap_eV",
            "crystallite_size_nm",
            "surface_area_bet_m2_g",
            "lattice_a_A",
            "unit_cell_volume_A3",
            "band_gap_indirect_eV",
        ],
        classification_targets=[],
        context_cols=["A_element", "synthesis_method", "temperature_K", "time_min", "pressure_MPa"],
    ),
}


def load_dataset(spec: DatasetSpec, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(data_dir / spec.csv_filename)
    if "unit_cell_volume_A3" in df.columns and "Z_formula_units" in df.columns:
        df["volume_per_formula_A3"] = df["unit_cell_volume_A3"] / df["Z_formula_units"]
    for col in spec.require_valid_cols:
        if col in df.columns:
            df = df.loc[df[col].notna()].copy()
    if spec.filter_col and spec.filter_value is not None and spec.filter_col in df.columns:
        df = df.loc[df[spec.filter_col].astype(str) == spec.filter_value].copy()
    for col in spec.categorical_features:
        if col in df.columns and df[col].dtype == bool:
            df[col] = df[col].astype(str)
        elif col in df.columns:
            df[col] = df[col].where(df[col].isna(), df[col].astype(str))
    return df


def make_train_test_split(
    df: pd.DataFrame,
    spec: DatasetSpec,
    target_col: str,
    task_type: str,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    valid_df = df.loc[df[target_col].notna()].copy()
    X = valid_df[spec.feature_cols].copy()
    y = valid_df[target_col].copy()

    if task_type == "classification" and y.dtype == bool:
        y = y.astype(int)

    stratify = None
    if task_type == "classification":
        counts = y.value_counts()
        n_test = int(np.ceil(len(y) * test_size))
        if len(counts) >= 2 and int(counts.min()) >= 2 and n_test >= len(counts):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    test_meta = valid_df.loc[X_test.index].copy()
    return X_train, X_test, y_train, y_test, test_meta
