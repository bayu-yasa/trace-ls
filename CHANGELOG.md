# Changelog

## 1.2.0 (2026-11-27)
* **Fold-consistent relocation** (`validation.FoldRanker`): a relocated event position that falls
  outside the event's test fold is scored by the model of that fold and ranked against its cells, so
  that no event is scored by a model fitted to it (in release 1.1 such positions took the percentile of
  the cell's own fold).  The unconstrained values are kept (`*_unconstrained` columns).
* **Cross-validated ensembles** (`validation.ensembles`): ENS-2 (expert-weighted PROMETHEE II + LR-B,
  the operational hazard map) and ENS-4 (the ensemble of earlier releases) are evaluated like any
  configuration; `priority.hazard_ensemble` selects the operational map.
* **Continuous Boyce index** and target-group top-20 % capture in `validation_summary.csv`.
* New step **reporting share** (`trace_ls/effort.py`, `effort` block): estimates the share of the
  catalogue's population gradient that is reporting effort from independent unit records (profile
  likelihood), calibrates the estimator for positional-error attenuation by parametric bootstrap, checks
  it with location-error-EM coefficients, contrasts fatal and non-fatal events, sweeps the
  effort-adjusted AUC over the share with two-stage intervals and break-even shares, and scores every
  configuration by its agreement with the independent records beyond exposure.
* New step **misspecified known truths** (`trace_ls/misspec.py`): seven data-generating processes
  (reporting effort, nonlinear hazard, effort not driven by population, anthropogenic hazard, mixed,
  latent field, exposure-dependent independent records) test conventional, target-group and
  effort-adjusted AUC.
* New step **cross-validation design** (`trace_ls/spatialcv.py`): validation repeated with 10/25/50 km
  blocks, a buffer and random folds (repeated fold assignments); criterion variogram ranges.
* Weight sensitivity is evaluated with the validation protocol (within-fold percentiles, P1/P2,
  target-group AUC); unit priority is ranked by PROMETHEE II (SAW and TOPSIS kept for agreement).
* Calibration of the known-truth experiment uses 100 background cells per event
  (`simulation.calibration_bg_ratio`).
* West Java run: 15 steps, 17 ledger blocks (head `9331c810…cf034`); relative to the release-1.1
  scoring of relocated positions (kept as `*_unconstrained`), fold-consistent relocation changes no
  P2 AUC by more than 0.003. New reference summaries in `results/westjava_reference/effort`,
  `misspecified` and `cv_design`.
* Continuous integration: the canonical-JSON test reads the output of the JavaScript verifier as UTF-8
  (fixes the Windows runs), and the reference-ledger job uses Python 3.13, the stack of the reference
  results (`requirements.txt`).
* 46 tests.

## 1.1.0 (2026-11-19)
* New step **7c – training under positional uncertainty** (`trace_ls/positional.py`,
  `positional` block of the configuration): logistic regression trained at reported cells
  (`LR`), on spatially averaged criteria (`LR-S`), by Monte Carlo multiple relocation
  (`LR-MC`) and by location-error EM (`LR-EM`), and the bias-controlled counterparts
  `LR-B`, `LR-B-MC`, `LR-B-EM`. The models share the folds, background and evaluation
  replicates of the main validation, so `LR`, `LR-S` and `LR-B` reproduce
  `validation_summary.csv`. A known-truth test fits the same models to synthetic catalogues
  and reports true AUC and coefficient recovery (`LR*`, `LR-B*`: fitted to true positions).
* Outputs in `outputs/<run>/positional/`; summaries in `results/westjava_reference/positional/`.
* All outputs of release 1.0.1 are unchanged (separate random streams); the ledger gains one
  block (14 in total) and the configuration digest, hence the unit proofs, change.
* Reference results produced with Python 3.13, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1,
  scikit-learn 1.9.1, Matplotlib 3.11.2 (`requirements.txt`, Dockerfile). Re-running release
  1.0.1 on this stack reproduced every output bit for bit except the diagnostic OLS of
  `priority_external_check.json` (differences < 1e-14).
* 42 tests (4 new: weighted Newton solver, EM with single candidates, EM weighting and
  relocation, end-to-end positional step).

## 1.0.1 (2026-10-05)
* Release used for the original submission (ledger head `018e86f1…461fa`).
