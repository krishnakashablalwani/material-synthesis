# Curated Datasets & Provenance (`data/`)

All datasets in `data/` contain strictly verified, non-fabricated scientific data compiled from `old/Paper.pdf`, peer-reviewed open-access primary literature (PubMed Central / Beilstein / Springer / ACS / Nature / RSC), the Crystallography Open Database (COD), the Materials Project (`mp-api`), and the workspace's existing `dataset.csv`. Original root files and `old/` were left untouched.

---

## Part 1: $\text{ZnFe}_2\text{O}_4$ Datasets

### 1. [`data/znfe2o4_dataset.csv`](znfe2o4_dataset.csv) — **26 rows × 24 columns**

Verified experimental synthesis conditions and measured structural, optical, magnetic, and photocatalytic properties of pure $\text{ZnFe}_2\text{O}_4$.

- **Synthesis / Input Features:**
  - `sample_id` (unique identifier)
  - `synthesis_method` (8 methods: `Microwave_Solid_State`, `Conventional_Solid_State`, `Polymerized_Complex`, `Solution_Combustion`, `Co_Precipitation`, `Sol_Gel_Auto_Combustion`, `Microwave_Hydrothermal`, `Citrate_Combustion`)
  - `temperature_K` (25/26 non-null; **440.65–1373.0 K**)
  - `time_min` (19/26 non-null; **5.0–240.0 min**)
  - `microwave_power_kW` (26/26 non-null; **0.0–3.2 kW**)
  - `pressure_MPa` (24/26 non-null; **0.101325 MPa** ambient; `NaN` for autogenous hydrothermal)
  - `pressure_regime` (`ambient` vs `autogenous_hydrothermal`)
- **Target Property Columns:**
  - `crystallite_size_nm` (22/26; **3.5–53.4 nm**)
  - `surface_area_bet_m2_g` (17/26; **1.0–49.0 m²/g**, BET $\text{N}_2$ adsorption)
  - `surface_area_xrd_m2_g` (3/26; **94.17–199.30 m²/g**, geometric XRD formula $6/(\rho_X D)$ from Nitika et al. 2021 — kept separate from BET)
  - `band_gap_direct_eV` (20/26; **1.81–3.60 eV**)
  - `band_gap_indirect_eV` (7/26; **0.22–2.50 eV**)
  - `lattice_a_A` (11/26; **8.389–8.50 Å**)
  - `unit_cell_volume_A3` (11/26; **590.4–614.1 Å³**)
  - `xray_density_g_cm3` (4/26; **5.324–5.42 g/cm³**)
  - `mb_rate_constant_h_inv` (4/26; **0.0005–0.232 h⁻¹**, methylene blue degradation from Dom et al. 2012)
  - `congo_red_rate_constant_h_inv` (4/26; **2.04–7.02 h⁻¹**, Congo red degradation from Behera et al. 2018)
  - `h2_evolution_rate_umol_h_g` (4/26; **31.7–133.5 µmol/(h·g.cat)** from Dom et al. 2012)
  - `quantum_yield_pct` (4/26; **0.05–0.19%** from Dom et al. 2012)
  - `saturation_magnetization_emu_g` (6/26; **0.025–25.91 emu/g**)
  - `coercivity_Oe` (6/26; **6.7–483.0 Oe**)
- **Sources:**
  1. Dom et al. (2012), _RSC Adv._ 2, 12782–12791 (`10.1039/c2ra21910g`, `old/Paper.pdf` Table 1, 4 rows)
  2. Jang et al. (2009), _Bull. Korean Chem. Soc._ 30(8), 1738–1742 (`10.5012/bkcs.2009.30.8.1738`, 8 rows)
  3. Behera et al. (2018), _Beilstein J. Nanotechnol._ 9, 436–446 (`10.3762/bjnano.9.42`, PMC5815280, 4 rows)
  4. Nitika et al. (2021), _Appl. Phys. A_ (`10.1007/s00339-021-04755-8`, PMC8288411, 3 rows)
  5. Green Sol-Gel Auto-Combustion (2022), _J. Electron. Mater._ (`10.1007/s11664-022-09813-2`, PMC9336534, 4 rows)
  6. Microwave-Assisted Hydrothermal QDs (2022), _ACS Omega_ (`10.1021/acsomega.2c04668`, PMC9453939, 2 rows)
  7. Citrate Combustion Spinel Study (2025), _Sci. Rep._ (`10.1038/s41598-025-99604-6`, PMC12075691, 1 row)

### 2. [`data/znfe2o4_tp_structural.csv`](znfe2o4_tp_structural.csv) — **34 rows × 38 columns**

Experimental temperature- and pressure-dependent crystallographic records for $\text{ZnFe}_2\text{O}_4$ from the Crystallography Open Database (COD).

- Includes **15 high-pressure synchrotron XRD points (0.0–24.4 GPa)** from Levy, Pavese & Hanfland (2000, `10.1007/s002690000117`) and **14 temperature-dependent points (300–1373.15 K)** from O'Neill (1992, `10.1127/ejm/4/3/0571`) & Solano et al. (2014).
- Targets: `a_angstrom` (8.176–8.448 Å), `unit_cell_volume_A3` (546.5–602.8 Å³), `xray_density_g_cm3` (5.313–5.861 g/cm³).

### 3. [`data/znfe2o4_literature_bandgaps.csv`](znfe2o4_literature_bandgaps.csv) — **20 rows × 8 columns**

Clean CSV parse of Table 3 from workspace root `dataset.csv` (`band_gap_eV`: 1.70–2.31 eV across 11 synthesis method labels, 2012–2023). Kept separate because these entries lack temperature, time, and pressure metadata.

---

## Part 2: $\text{AFe}_2\text{O}_4$ Datasets (where `A` is any metal)

### 4. [`data/afe2o4_dataset.csv`](afe2o4_dataset.csv) — **178 rows × 46 columns**

DFT dataset from **Materials Project (`mp-api`)** covering all metal-containing $\text{AFe}_2\text{O}_4$ and $\text{Fe}_3\text{O}_4$ entries across **28 distinct metals**:
`Al, Ba, Be, Ca, Cd, Co, Cu, Dy, Er, Fe, Ga, Hg, In, Li, Lu, Mg, Mn, Mo, Na, Ni, Sm, Sr, Ti, Tm, V, Y, Yb, Zn`.

- **Metal Descriptors (`pymatgen.core.Element`):** `A_element`, `A_category`, `A_is_transition_metal`, `A_atomic_number`, `A_atomic_mass`, `A_group`, `A_row`, `A_electronegativity`, `A_atomic_radius_A`, `A_mendeleev_no`, `A_ionization_energy_eV`, `A_d_electrons`.
- **State Conditions & Structure Features:** `temperature_K` (0.0 K), `pressure_GPa` (0.0 GPa), `crystal_system` (7 systems), `space_group` (39 groups), `space_group_number`, `a_conv_angstrom`–`gamma_conv_deg` (conventional standard cell via `SpacegroupAnalyzer`), `volume_conv_A3`, `a_prim_angstrom`, `volume_per_atom_A3`, `has_icsd_entry`, `icsd_count`, `theoretical`.
- **Target Properties:** `formation_energy_eV_atom` (-2.46 to -0.0429 eV/atom), `energy_above_hull_eV` (0.0–2.146 eV), `is_stable`, `band_gap_eV` (0.0–2.259 eV), `is_gap_direct`, `is_metal_dft`, `density_g_cm3` (3.244–7.052 g/cm³), `is_magnetic`, `ordering`, `magnetization_per_formula_muB` (0.0–15.0 $\mu_B$).

### 5. [`data/afe2o4_experimental_tp.csv`](afe2o4_experimental_tp.csv) — **269 rows × 38 columns**

Experimental temperature- and pressure-dependent crystallographic records across **13 metals** (`Al, Ba, Ca, Cd, Co, Cu, Fe, Mg, Mn, Ni, Sr, Ti, Zn`) from COD.

- `temperature_K`: 8.0–1430.0 K (107 explicitly reported; `is_ambient_temp_assumed` flags ambient default 298.15 K).
- `pressure_GPa`: 0.0–63.3 GPa (103 explicitly reported across `Ca, Fe, Mg, Ti, Zn`; `is_ambient_pressure_assumed` flags ambient default).
- Targets: `a_angstrom`, `b_angstrom`, `c_angstrom`, `unit_cell_volume_A3` (220.8–2356 Å³), `xray_density_g_cm3` (263/269 non-null, 3.079–6.725 g/cm³), `crystal_system`, `space_group`.

### 6. [`data/afe2o4_experimental_properties.csv`](afe2o4_experimental_properties.csv) — **40 rows × 33 columns**

Verified experimental synthesis and optical/structural/magnetic measurements across **10 metals** (`Ca, Cd, Co, Cu, Fe, Mg, Mn, Ni, Sn, Zn`) compiled from `PMC13599657` (_iScience_ 2026 Table 1), `PMC12075691` (_Sci. Rep._ 2025), `PMC13626155` (_RSC Adv._ 2026), `PMC12501840` (_RSC Adv._ 2025), and `data/znfe2o4_dataset.csv`.

- Includes `band_gap_eV` (34/40; **0.10–3.60 eV**), `vbm_V_vs_NHE_pH7` & `cbm_V_vs_NHE_pH7` (10/40), `crystallite_size_nm` (26/40), `surface_area_bet_m2_g` (20/40), `lattice_a_A` (14/40), `saturation_magnetization_emu_g` (8/40), `coercivity_Oe` (8/40).

---

## Key Caveats & Limitations

1. **Regime separation (DFT vs. Experimental):** Materials Project `band_gap_eV` values (`afe2o4_dataset.csv`) are 0 K GGA/GGA+U DFT values, which systematically underestimate experimental optical band gaps (e.g., DFT `ZnFe2O4` max 1.69 eV vs. experimental ~1.81–2.31 eV). Do not pool DFT and experimental band gaps without a regime feature or separate models.
2. **Photocatalytic $\text{H}_2$ evolution & Quantum Yield sparsity:** Only `old/Paper.pdf` (Dom et al. 2012, 4 rows) reports directly comparable $\text{H}_2$ evolution rate, quantum yield, and MB rate constant under identical reactor conditions. Models predicting $\text{H}_2$ evolution / quantum yield have small-sample constraints ($n=4$) and should report leave-one-out / honest uncertainty rather than training on synthetic interpolations like `old/train_ml_models.py` did.
3. **Surface area methods:** `surface_area_bet_m2_g` (BET $\text{N}_2$ adsorption) and `surface_area_xrd_m2_g` (geometric XRD sphere approximation from Nitika et al. 2021) are stored in separate columns because they are not directly interchangeable.
4. **Hydrothermal & synthesis pressures:** Synthesis papers at ambient furnace/hotplate conditions operate at 0.101325 MPa; hydrothermal autogenous pressure (`PMC9453939`) was not numerically measured in the paper (`pressure_MPa = NaN`). True multi-GPa pressure variation is captured in `znfe2o4_tp_structural.csv` and `afe2o4_experimental_tp.csv`.
