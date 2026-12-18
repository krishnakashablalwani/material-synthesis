from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.featurizer import featurize_metal

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OLD_DIR = ROOT_DIR / "old"

ELEMENTAL_COLS = [
    "A_element",
    "A_is_metal",
    "A_category",
    "A_is_transition_metal",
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


@pytest.mark.parametrize(
    "csv_name",
    [
        "znfe2o4_dataset.csv",
        "znfe2o4_tp_structural.csv",
        "afe2o4_dataset.csv",
        "afe2o4_experimental_tp.csv",
        "afe2o4_experimental_properties.csv",
    ],
)
def test_curated_csvs_exist_and_non_empty(csv_name: str) -> None:
    path = DATA_DIR / csv_name
    assert path.is_file(), f"Missing curated dataset: {path}"
    df = pd.read_csv(path)
    assert len(df) > 0, f"Curated dataset is empty: {path}"
    assert len(df.columns) > 0


def test_paper_pdf_intact_and_old_files_removed() -> None:
    assert OLD_DIR.is_dir()
    paper_path = OLD_DIR / "Paper.pdf"
    assert paper_path.is_file() and paper_path.stat().st_size > 0
    assert [p.name for p in OLD_DIR.iterdir()] == ["Paper.pdf"]
    for removed_name in ["dataset.csv", "train.py", "predictions.csv"]:
        assert not (ROOT_DIR / removed_name).exists()
    assert not (DATA_DIR / "znfe2o4_literature_bandgaps.csv").exists()


@pytest.mark.parametrize(
    "csv_name",
    [
        "afe2o4_dataset.csv",
        "afe2o4_experimental_tp.csv",
        "afe2o4_experimental_properties.csv",
    ],
)
def test_featurize_metal_matches_csv_exactly(csv_name: str) -> None:
    df = pd.read_csv(DATA_DIR / csv_name)
    unique_metals = df[ELEMENTAL_COLS].drop_duplicates(subset=["A_element"])
    assert len(unique_metals) > 0

    for _, row in unique_metals.iterrows():
        symbol = str(row["A_element"])
        desc = featurize_metal(symbol)
        assert set(desc.keys()) == set(ELEMENTAL_COLS)

        for col in ELEMENTAL_COLS:
            csv_val = row[col]
            feat_val = desc[col]
            if pd.isna(csv_val) and pd.isna(feat_val):
                continue
            if isinstance(csv_val, (float, np.floating)) or isinstance(feat_val, float):
                assert float(feat_val) == pytest.approx(float(csv_val), rel=1e-4, abs=1e-4), (
                    f"{csv_name} mismatch for {symbol}.{col}: {feat_val} vs {csv_val}"
                )
            else:
                assert feat_val == csv_val, (
                    f"{csv_name} mismatch for {symbol}.{col}: {feat_val!r} vs {csv_val!r}"
                )


@pytest.mark.parametrize("symbol", ["Cr", "Sc", "Zr", "V", "Bi", " cr ", "Db"])
def test_featurize_metal_works_for_unseen_and_edge_metals(symbol: str) -> None:
    desc = featurize_metal(symbol)
    assert set(desc.keys()) == set(ELEMENTAL_COLS)
    assert desc["A_is_metal"] is True
    assert desc["A_element"] == symbol.strip().capitalize()
    assert isinstance(desc["A_atomic_number"], int) and desc["A_atomic_number"] > 0


@pytest.mark.parametrize(
    "bad_input",
    ["O", "Cl", "He", "Si", "Ge", "As", "Xx", "", "   ", None],
)
def test_featurize_metal_rejects_non_metals_and_invalid_inputs(bad_input: object) -> None:
    with pytest.raises(ValueError):
        featurize_metal(bad_input)
