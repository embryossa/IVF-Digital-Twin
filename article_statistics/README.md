# Statistics of the article: code and value-by-value check

Manuscript CSBJ-D-26-01200, *Evidence Beyond AUC: Orchestrating Data, Uncertainty and Early Warning in IVF
Digital Twin Pipelines* (revision R1). The tag `csbj-r1` marks the version that the manuscript cites.

The code recalculates the reported statistics from the de-identified analysis tables and compares each value
with the number printed in the article.

**Author run:** 907 entries compared, 907 agree. In 886 every number is identical after rounding to the
printed digits. In 21 the estimate is identical and a bootstrap limit differs by at most 0.007, because the
original interval was drawn with another random sequence. All entries are listed in
[`author_report/comparison.csv`](author_report/comparison.csv) (columns: identifier, place in the article,
printed value, calculated value, result). An entry can hold several numbers, for example an estimate with its
interval.

## Contents

| File | Purpose |
|---|---|
| `reproduce_article.py` | calculates the statistics and compares them with the article |
| `kitstats.py` | AUC, Brier score, O/E, calibration slope and intercept, bootstrap, Wilson interval |
| `article_values.csv` | values printed in the article, with their place and the tolerance for resampled limits |
| `author_report/comparison.csv` | result of the author run on the study tables |
| `make_example_tables.py` | writes random tables with the same columns |
| `DATA_SCHEMA.md` | description of the seven analysis tables |
| `requirements.txt` | package versions of the author run |

## Data

The analysis tables contain patient-level records and are **not** in this repository. Access is controlled and
requires approval from the data-holding institutions (see *Data and code availability* in the article).
Without the tables you can read the methods in the code, inspect the author report and run the code on random
tables:

    pip install -r requirements.txt
    python make_example_tables.py --out example_tables
    python reproduce_article.py --example --tables example_tables --report example_report

The random tables are not derived from study data, and their results have no clinical meaning. With the study
tables the command is

    python reproduce_article.py --tables <folder> --report <folder>

It takes about one minute, writes `calculated_values.csv` and `comparison.csv`, and returns a non-zero exit
code if any value differs.

## What is covered

| Place in the article | Statistics |
|---|---|
| Table 2; Table S19 A–E; Abstract and Results | pooled and within-center discrimination, center results, exclusions, standardized differences, disagreement (centers A–D, release 7.0) |
| Results, Disagreement and Center shift | agreement limits, correlation of the fused sources, risk bands, between-center variance, calibration by center |
| Table S8; Table S20 C; Results, Stage forecasts | center D pregnancy, stage and euploidy estimates (release 7.1) |
| Results, Process control; Table S21 (detection rate) | laboratory indicators, CUSUM and EWMA replay at center D |
| Table 4; Tables S11, S12, S20 A, B, D, S24 (2026 analyses) | center E discrimination, calibration, analysis sets, returning patients |
| Table S18 | reconstruction of the Layer 7 fusion and sensitivity to its weights |
| Table S25 A, B; Table S26 A, E | simple models on the same information, input provenance, substituted inputs |
| Results, Center E (stage funnel) | observed-to-forecast ratios, comparison with average development rates |

Predictions of the Digital Twin, TabPFN, Laya and the other trained models are read from the tables; they are
not recalculated here. In Table S25 A the simple models are fitted by the code. In Table S25 B the stored
predictions of the locally fitted models are used.

## What is not covered

These results need the trained software, images, raw logs or archived files that the seven tables do not hold:

- historical held-out results of the development stage (Table 3, held-out columns) and the development of the
  DT layers;
- preprocessing sensitivity and refits of KAT (Table S17);
- representation sensitivity with TabFM and TabPFN-3 (Table S9) and the comparison of releases (Table S6);
- paired and component-level reruns with substituted inputs (Table S26 B–D);
- number of returning patients by analysis set, except the scored transfers of 2026 (Table S24);
- extended clinical feature blocks (Table S14), calibration diagnostics and information sets (Table S25 C, D);
- data-quality screening, silent failures and temporal-integrity tests (Tables S1, S2, S5, S7);
- laboratory indicators of center E (Table S13 A) and eligibility sensitivity of the replay (Table S23);
- simulation of the CUSUM thresholds (Table S3); the thresholds are used as given;
- the center-intercept sampling experiment, the six-layer effective number (1.56) and the historical
  covariance correction (Results, Disagreement and Center shift);
- embryo-image models, culture-risk models and incubator analyses;
- bootstrap comparisons described only in the Supplementary Notes.

The behavior of the software itself can be checked with the synthetic scenarios in
[`../reviewer_kit`](../reviewer_kit).

## Notes on definitions

- Within-center AUC is the mean of the center-specific AUCs weighted by the number of cycles.
- O/E is the number of observed pregnancies divided by the sum of predicted probabilities.
- Intervals are percentile intervals of 2,000 resamples. Cycles are resampled within centers for A–D, and
  patients with all their transfers at center E, except in Tables 4 and S11, where the original
  transfer-level intervals are reproduced.
- The seeds are fixed in the code.

The code is distributed under the license of this repository (PolyForm Noncommercial 1.0.0).
