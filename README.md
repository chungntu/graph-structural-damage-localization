# Graph-Based Structural Damage Localization through Modal Relative Motion

Chung Truong Thanh and Thanh Bui Tien
[Structural Durability & Health Monitoring](https://doi.org/10.32604/sdhm.2026.092616) · Accepted 9 November 2026
Correspondence and data requests: chungtt@ntu.edu.vn

The analysis ranks 122 connections between 58 sensor channels at the Hell Bridge Test Arena (HBTA). The fused score ranks the DS1 connection first. Continuous localization recovers all seven single-site states within one bay. DS7 has two sites and remains unresolved.

## Inputs

Download [Supplementary Code S1 from the journal](https://www.techscience.com/doi/10.32604/sdhm.2026.092616/s1). Save the original ZIP in the repository root and run the following command with Python 3.10 or newer.

```text
python scripts/import_supplement.py TSP_SDHM_92616-s001.zip
```

The importer checks the archive SHA-256 and reads the nested ZIP. It copies five arrays into cache/, the fixed sensor graph into topology/ and the DS1 permutation results into outputs/. It leaves different existing files untouched. If the publisher changes the packaging, extract both archives and copy cache/, topology/ and outputs/ds1_sweep_validation.json from code_repository/hbta_physics_informed_frf/ to the corresponding paths here.

The [HBTA benchmark](https://doi.org/10.5281/zenodo.10507956) supplies the original measurements under CC BY 4.0. The [sensor layout](https://doi.org/10.5281/zenodo.14028239) documents the bridge geometry. For Figure 8 or extraction from scratch, place data_100Hz.h5 in the repository root. Figure 8 also accepts an absolute path in HBTA_RAW_HDF5.

## Setup

Use Python 3.10 or newer. Run every command from the repository root.

```text
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests -q -o pythonpath=src
```

Set `$env:PYTHONPATH = (Resolve-Path src).Path` in PowerShell or `export PYTHONPATH="$PWD/src"` in Bash.

## Analyze the supplied features

```text
python -m hbta_frf.run_topk_spatial_localization --sweep-features cache/all_damage_sweep_modal_features.npz --noise-features cache/p2_noise_modal_features.npz --frf-dataset cache/p2_noise_frf_dataset.npz --edge-list topology/hbta_physical_edge_list.csv --output-json outputs/topk_spatial_localization.json --output-figure outputs/topk_spatial_localization.png
python -m hbta_frf.run_bandwidth_logscale_sweep --sweep-features cache/all_damage_sweep_modal_features.npz --noise-features cache/p2_noise_modal_features.npz --frf-dataset cache/p2_noise_frf_dataset.npz --edge-list topology/hbta_physical_edge_list.csv --output-json outputs/bandwidth_logscale_sweep.json
python -m hbta_frf.run_sensitivity_checks --sweep-features cache/all_damage_sweep_modal_features.npz --frf-dataset cache/p2_noise_frf_dataset.npz --edge-list topology/hbta_physical_edge_list.csv --ds1-sweep-json outputs/ds1_sweep_validation.json --output-json outputs/sensitivity_checks.json
```

The JSON files in outputs/ report continuous localization and pool-size sensitivity, bandwidth sensitivity, and checks of grid resolution, normalization and topology permutations.

## Generate figures

Run the scripts below in any order after the analysis. Images go to figures/. The results script also writes outputs/discrete_benchmark.json.

| Figure | Command |
|---|---|
| 2 | `python scripts/make_fig_edge_gradient.py` |
| 3 | `python scripts/make_fig_modal_fusion.py` |
| 4 | `python scripts/make_fig_smoothing.py` |
| 6 | `python scripts/make_fig_layout.py` |
| 7 | `python scripts/make_fig_damage_states.py` |
| 8 (requires raw measurements) | `python scripts/make_fig_modal_quality.py` |
| 9 | `python scripts/make_fig_ds1_fused.py` |
| 10â€“13 | `python scripts/make_fig_results.py` |
| 14 | `python scripts/make_fig_poolsize.py` |

Figures 1 and 5 are a workflow diagram and a photograph.

## Optional extraction from measurements

Use the supplied S1 features for comparisons with the published tables and figures. In a separate run from local raw measurements, small differences in modal fitting affected some narrow-bandwidth sensitivity values. The primary localization results and DS1 rank were unchanged.

In a separate checkout, copy only topology/hbta_physical_edge_list.csv from the imported inputs and place the raw file as described above. Set PYTHONPATH as in Setup. Run these commands before the analysis to regenerate the arrays and permutation results.

```text
python -m hbta_frf.prepare_frf_dataset --source data_100Hz.h5 --output cache/p2_noise_frf_dataset.npz
python -m hbta_frf.extract_modal_features --dataset cache/p2_noise_frf_dataset.npz --output cache/p2_noise_modal_features.npz
python -m hbta_frf.run_frf_audit --source data_100Hz.h5 --cache cache/healthy_p2_noise_frf_audit.npz --output-json outputs/frf_audit.json --output-figure outputs/frf_audit.png
python -m hbta_frf.run_ds1_localization_audit --features cache/p2_noise_modal_features.npz --frf-dataset cache/p2_noise_frf_dataset.npz --edge-list topology/hbta_physical_edge_list.csv --output-json outputs/ds1_localization_audit.json --output-figure outputs/ds1_localization_audit.png
python -m hbta_frf.run_ds1_sweep_validation --source data_100Hz.h5 --noise-features cache/p2_noise_modal_features.npz --noise-audit outputs/ds1_localization_audit.json --edge-list topology/hbta_physical_edge_list.csv --output-cache cache/ds1_sweep_modal_features.npz --output-json outputs/ds1_sweep_validation.json --output-figure outputs/ds1_sweep_validation.png
python -m hbta_frf.run_all_damage_sweep_region --source data_100Hz.h5 --noise-features cache/p2_noise_modal_features.npz --frf-dataset cache/p2_noise_frf_dataset.npz --edge-list topology/hbta_physical_edge_list.csv --output-cache cache/all_damage_sweep_modal_features.npz --output-json outputs/all_damage_sweep_region.json --output-figure outputs/all_damage_sweep_region.png
```
