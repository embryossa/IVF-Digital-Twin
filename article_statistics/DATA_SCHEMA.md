# Analysis tables

Seven CSV files (UTF-8, comma, decimal point). One row is one cycle, transfer, embryo or retrieval. The
tables hold ordinal codes instead of identifiers; names, dates, chart numbers and clinic names are absent.
They are patient-level records and are not distributed here. `make_example_tables.py` writes random files
with these columns.

Probabilities are between 0 and 1. Empty cells mean that a value was not recorded or not calculated.

## four_center.csv — centers A–D, release 7.0, retrieval stage

| Columns | Meaning |
|---|---|
| `record`, `center` | ordinal code; center letter A–D |
| `pregnancy` | clinical pregnancy (0/1) |
| `dt` | combined estimate of the Digital Twin (Layer 7) |
| `sim_cycle`, `sim_transfer` | biological simulation, whole cycle and per transfer |
| `kat`, `kan`, `ft` | Layer 3 ensemble, its spline network and FT-Transformer |
| `diffusion`, `graph` | Layers 5 and 6; `graph` is available in centers A and D |
| `tabpfn`, `tab_low`, `tab_high` | tabular foundation model and its exported interval |
| `laya`, `laya_fields`, `laya_unknown` | fine-tuned Laya; version with four additional fields; the same fields set to unknown |
| `match_graph`, `match_context` | the 18-variable pattern also occurs in the graph-training or TabPFN context records |
| `age`, `attempt`, `follicles`, `oocytes`, `mii`, `zygotes`, `blastocysts`, `good_blastocysts` | recorded inputs |
| `amh`, `afc`, `bmi` | values used by the Digital Twin (population defaults in this cohort) |

## laya_development.csv — held-out development partition

`pregnancy`, `laya`, `kan`.

## center_d_transfers.csv — center D, release 7.1

| Columns | Meaning |
|---|---|
| `record`, `pregnancy`, `transfer_day`, `age` | ordinal code, outcome, day of transfer, female age |
| `view` | input view: `transfer` or `retrieval_fallback` |
| `output_kind` | `per_transfer` or `current_cycle` |
| `dt`, `layer7`, `retrieval_dt` | clinical output, conditional Layer 7 estimate, output of the retrieval view |
| `sim_transfer`, `layers1_4`, `kat`, `diffusion`, `graph`, `bayes` | component outputs |
| `mii`, `zygotes`, `blastocysts`, `good_blastocysts`, `input_blastocysts` | recorded counts; blastocyst count supplied to the model |
| `med_*`, `lo_*`, `hi_*` | forecast median and interval for `zygotes`, `blastocysts`, `good` |
| `amh_imputed`, `bmi_imputed`, `afc_source`, `sperm_inferred`, `attempt_imputed` | input provenance |

## center_d_euploidy.csv — center D, tested embryos

`cycle` (ordinal code), `result` (`euploid`, `aneuploid`, `other`), `age`, `dt_euploid`.

## center_d_process.csv — center D, laboratory table in calendar order

`order`, `reference_window` (true/false) and, for fertilization (`FR`), blastocyst (`BlR`) and maturation
(`MIIR`) rates, the numerator `*_x` and the denominator `*_n`.

## center_e_fresh.csv — center E, fresh transfers

| Columns | Meaning |
|---|---|
| `record`, `patient`, `year`, `file_order` | ordinal codes, year of the program, row order of the source file |
| `pregnancy`, `ectopic`, `delivery_field` | clinical pregnancy; ectopic; delivery field completed |
| `transfer_day`, `donor`, `view`, `output_kind` | transfer day, donor flag, input view, output type |
| `dt`, `layer7`, `retrieval_dt` | clinical output, Layer 7 estimate, output of the retrieval view |
| `source_simulation`, `source_kat`, `source_graph` | estimates that enter the fusion |
| `prior_pull`, `weight_kat`, `weight_graph` | normalized weights of the fusion |
| `tabpfn`, `kpi_network`, `laya` | comparators applied without local training |
| `lr`, `hgb`, `tabpfn_local` | models fitted locally: out-of-fold for 2023–2025, fitted on 2023–2025 for 2026 |
| `age`, `amh`, `afc`, `bmi`, `attempt`, `sperm_source`, `follicles`, `oocytes`, `mii`, `input_blastocysts` | inputs of the Digital Twin after substitution |
| `x_b_*` | 19 recorded inputs of the local models before substitution |
| `mii_table`, `obs_*`, `med_*`, `lo_*`, `hi_*`, `blastocysts` | observed stage counts and forecasts |
| `amh_imputed`, `bmi_imputed`, `afc_source`, `attempt_imputed`, `sperm_inferred` | input provenance |

## center_e_frozen.csv — center E, frozen transfers

`record`, `patient` (same codes as the fresh table), `year`, `pregnancy`, `lr_m0`, `lr_m0_transfer`
(logistic models without and with the transfer block).
