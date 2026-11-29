# Forgetting without erasure? Theory and tests for permanent, gated memory in single cells

Code and data for:

> Prabakaran, S. Forgetting without erasure? Theory and tests for permanent, gated memory in single cells. *Submitted to Journal of the Royal Society Interface.*

Single cells such as the ciliate *Stentor* habituate, recover and retain savings. This repository formalizes two memory architectures — **decaying memory**, in which every memory variable relaxes at rest, and a **permanent store read through a stimulus-keyed gate** — and tests them against published *Stentor coeruleus* results and recorded *Stentor roeselii* behaviour (Dexter et al. 2019; Trinh et al. 2019).

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Simulation, fitting and analysis scripts (below) |
| `data/` | Result tables underlying every figure and table; `published_targets.csv` is Table S1 and `fit_results.csv` is Table S2 |
| `data/raw/` | Place the two published *S. roeselii* spreadsheets here (see `data/raw/README.md`); not redistributed |
| `figures/` | Figures 1–7 and figure S1 as submitted |
| `results/` | Created when scripts run (git-ignored) |

## How to reproduce every figure and table

Install: `pip install -r requirements.txt` (Python 3.11). Run every script **from `code/`**; inputs come from `../data/`, outputs go to `../results/` (created automatically). Figures in `figures/` are the submitted versions; scripts write unstyled or identical versions to `results/`.

| Output (manuscript) | Script (in `code/`) | Inputs | Runtime | Check |
|---|---|---|---|---|
| Figure 1; 6,000-set sweeps per model | `fig1_memory_models.py` | `models.py` (seed 1, bounds in docstring) | ~2 min | `results/key_sweep.csv`, `long_sweep.csv` = `data/sweeps/*` exactly |
| Figure 2; Theorem 2 checks; Table 1 hierarchy values | `corrections_code.py`, then `values.py` | `data/eckert_sweep_mu1.csv`, `data/decay_rate_check.csv` | ~15 s | = `data/*` tables exactly |
| Eckert sweeps (raw) | `eckert_sweep.py 200`, `eckert_mu1.py` | `data/eckert/sensitivity_*_concat/*.txt` | long (12 processes) | outputs = `data/eckert/eckert_sweep.json`, `eckert_mu1.json` |
| Eckert published-parameter runs | `eckert_run.py CIFF > ../results/logs/ciff.log`, same for `CNF` | — | ~20 s each | logs supplied in `data/eckert/logs/` |
| Section 2.2: 86.5% overshoot, median 0.12/μ₁; `eckert_sweep_mu1.csv`; `decay_rate_check.csv` | `eckert_summary.py` | `data/eckert/*.json`, `results/logs/*.log` | ~30 s | values printed to `results/eckert_summary.txt` |
| Figure 3 | `fig3_switching_fit.py` | `data/fits/fit_{A,A2,D}_local_v3.json` | ~40 s | |
| Table S2 (`fit_results.csv`) | `table_s2_fit_results.py` | same three fits | ~7 s | = `data/fit_results.csv` exactly |
| Step detection 32%/31%, progeny slopes 0.68/0.70, divergence predictions | `validation_and_divergence.py` | same three fits | ~1 min | printed; `results/final_results.pkl` |
| Fits themselves (optional; slow) | `run_fit.py <A|A2|D> 5` then `SM_TAG=_v3 python local_fit.py <model>` | `data/published_targets.csv` (Table S1) | hours | final fits supplied in `data/fits/` |
| Figure 4 and its tables | `fig4_capacity_keys.py`; `make_matched_savings.py`, `make_pooled_*.py` | `models.py` | minutes | = `data/matched_savings.csv`, `data/pooled_*.csv` |
| Figure 5 | produced by `corrections_code.py` | | | |
| Figure 6 and its tables | `fig6_division.py`; `make_division_*.py` | `models.py` | minutes | = `data/division_*.csv` |
| Figure 7 and its statistics | `stentor_roeselii_data_test.py` | `data/raw/Dexter_2019_DataS1.xlsx`, `data/raw/Trinh_2019_Table1.xlsx` | ~2 min | `results/data_test_summary.txt` |
| Figure S1 | `extinction.py`, then `figS1_extinction.py` | — | seconds | = `data/extinction_results.csv` |

### Output filenames vs figure numbers
Scripts keep the working filenames used during the analysis: `fig1_memory_models.png` = Figure 1; `fig2_theorem_checks_regenerated.png` = Figure 2; `fig_switching_fit.png` = Figure 3; `fig3_eckert_capacity.png` = Figure 4; `fig5_hierarchy_regenerated.png` = Figure 5; `fig6_division.png` = Figure 6; `fig7_data_test_regenerated.png` = Figure 7; `fig5_extinction.png` = figure S1.

### One-command check
`cd code && python run_all.py` runs every script above (about 5 min, excluding the optional fits and raw Eckert sweeps) and compares 23 output tables with `data/`. On the reference machine all 23 were identical.

## Data files

- `data/published_targets.csv` (Table S1) and `data/fit_results.csv` (Table S2).
- `data/fits/`: every fit checkpoint from the fitting run (`fit_<model>_<seed>.json` from differential evolution, `fit_<model>_local*.json` from local refinement; `_v3` are the final fits used in the paper), `final_results.pkl`, `validations.pkl`, `divergence.pkl`.
- `data/eckert/`: `eckert_sweep.json`, `eckert_mu1.json`, Eckert et al. sensitivity files (byte-identical to github.com/vms10/cell_habituation, commit 509c44d), `logs/ciff.log`, `logs/cnf.log`.
- `data/sweeps/`: `key_sweep.csv`, `long_sweep.csv`; the 7-day sweep arrays are regenerated by `fig1_memory_models.py`.
- `data/raw/README.md`: download links for the two published *S. roeselii* spreadsheets (not redistributed; parsed tables are in `data/`).
- JSON files also have `.jsonl` copies where noted; scripts read either.

## Scripts (modules)

| Script | Contents |
|---|---|
| `models.py` | Deterministic access (single and pooled store) and two-timescale decaying models |
| `stochastic_models.py` | Stochastic two-state single-cell models, targets, objective, step detector, divergence functions |
| `hier_v2.py` | Store-and-gate model of the *S. roeselii* avoidance hierarchy |
| `extinction.py` | Extinction extension: access model vs Rescorla–Wagner |

## Data sources

- Dexter, J.P., Prabakaran, S. & Gunawardena, J. (2019). *Curr. Biol.* 29, 4323–4329.e2. https://doi.org/10.1016/j.cub.2019.10.059
- Trinh, M.K., Wayland, M.T. & Prabakaran, S. (2019). *J. R. Soc. Interface* 16, 20190410. https://doi.org/10.1098/rsif.2019.0410
- Rajan et al. 2023, 2026; Rajan & Marshall 2025 (text-reported results in `data/published_targets.csv`).
- Eckert et al. (2024) models: https://github.com/vms10/cell_habituation (GPL-3.0).

## Licence

GPL-3.0 (see `LICENSE`).
