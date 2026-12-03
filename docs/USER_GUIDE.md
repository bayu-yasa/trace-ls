# TRACE-LS user guide

## 1. Inputs

### 1.1 Analysis grid (`paths.grid_parts`)
One or more CSV files with one row per grid cell, merged on the rounded metric
coordinates `x_m`, `y_m` (cell centres, UTM zone given in `grid.utm_zone`).

| Column | Unit | Used as |
|---|---|---|
| `lon`, `lat` | degrees | projection check, maps |
| `x_m`, `y_m` | m (UTM) | grid index, spatial blocks, Monte Carlo relocation |
| `slope_mean` | degrees | criterion `slope` |
| `rain_map` | mm yr⁻¹ | criterion `rain_map` |
| `rain_r3max` | mm | criterion `rain_r3max` (mean annual maximum 3-day total) |
| `lc_10` … `lc_95` | fraction | ESA WorldCover class fractions → `landcover` score |
| `litho_class` | class 1–3 | criterion `material` (part C, see 1.2) |
| `litho_group` | text | lithological group for the LR-L model (part C) |
| `soil_clay` | % | fallback for `material` if `litho_class` covers < `min_valid_fraction` of the study area |
| `dist_river` | m | criterion `dist_river` (cost; log1p transform) |
| `pop` | persons per cell | exposure; reporting-effort covariate and target-group weights |
| `adm2_code` | integer | regency/city membership (`study_area_unit_column`) |

Missing values are encoded as −9999. Cells whose water fraction (`lc_80`) exceeds
`max_water_fraction`, and cells outside every unit of `study_area_unit_column`, are excluded.

### 1.2 Lithology (grid part C)
`scripts/prepare_lithology.py` converts the 1:100,000 geological map of Badan Geologi
(GeoMap, one shapefile per regency/city, `geologi_ar_100k_<name>.shp`) into grid part C
without GDAL: it reads the SHP/DBF files (folders or the downloaded zip archives), assigns
each cell centre to the polygon containing it (even–odd rule; cells within `--fill-km` of a
polygon take the nearest unit) and scores each map unit 1 (low), 2 (moderate) or 3 (high).

```bash
python scripts/prepare_lithology.py SHP_DIR data/trace_ls_grid_partA_terrain_500m.csv \
    data/trace_ls_grid_partC_litho_500m.csv --scores config/lithology_scores.csv
```
`config/lithology_scores.csv` holds one row per map unit (`key` = symbol | description) with
`score`, `group` and `status` (`expert` in the reference run: the three-class scheme of the AHP
expert panel, applied to map units by the keyword rules). To change a unit, edit `score`/`group`,
set `status` to `reviewed` and re-run; the table is registered in the ledger (`paths.sources`), so
every score change is traceable.

### 1.3 Inventories (`paths.inventory`)
Each source has a `name`, `path` (CSV or XLSX with `sheet`) and an `adapter`:
* `nasa_glc` – NASA Global Landslide Catalog export (`event_id`, `event_date`,
  `longitude`, `latitude`, `location_accuracy` categories, …).
* `uglc` – Unified Global Landslide Catalogue (`OLD ID`, `START DATE`, `ACCURACY` in m,
  sentinel −99 999 / `ND`, …).
* `generic` – provide a `columns:` mapping for `lon`, `lat`, `date` and either
  `accuracy_km` or `accuracy_m`.

Column names are matched case-insensitively; if a required column is not found the
error message lists the available columns. Override any mapping with `columns:`.

### 1.4 Regency/city files
* `paths.admin` – `adm2_code, adm2_name[, area_km2]` (exported by the GEE script).
* `paths.unit_counts` (optional) – independently recorded events per regency/city,
  columns set in `priority.counts` (`name_column`, `count_column`, optional
  `offset_column` for the exposure offset of the Poisson count model). Names are matched
  after normalisation that keeps the *Kabupaten*/*Kota* distinction; unresolved names are
  listed in `priority_external_check.json` and can be fixed with `name_map`.

### 1.5 Source files (`paths.sources`)
Scripts and tables that produced inputs outside the package (Earth Engine script,
lithology script, score table) are hashed into the first ledger block as `source`
artefacts; a missing file stops the run.

## 2. Configuration
All parameters live in one YAML file (see `config/westjava.yaml`, fully commented).
The file itself is hashed into the ledger, so any change produces a new, distinguishable run.

| Section | Main keys |
|---|---|
| `inventory` | lineage rules, near-duplicate policy, period, snap distance |
| `criteria`, `weights.expert` | criterion columns, directions, transforms, expert weights |
| `proposal_scheme` | baseline B0 (class overlay) |
| `promethee` | thresholds `q_frac`, `p_frac`; optional `sensitivity` grid of (q, p) |
| `validation` | block size, folds, background ratio, Monte Carlo realisations, support radius, accuracy bins, `extra_models`, `target_group_evaluation`, `target_group_gamma`, `pairs` |
| `simulation` | known-truth experiment (`enabled`, `n_rep`, `n_real`, `seed`) |
| `sensitivity` | Dirichlet concentrations, draws |
| `priority` | hazard models, indicators and weights, count file columns, bootstrap |
| `ledger` | cell Merkle tree, unit proofs |

### 2.1 Models
Core models: B0 class overlay; SAW, TOPSIS and PROMETHEE II with expert (`exp`), entropy
(`ent`), CRITIC (`crit`) and LR-derived (`lr`) weights; logistic regression `LR` and the
support-matched `LR-S`. Optional models (`validation.extra_models`) address catalogue biases:

| Model | Idea |
|---|---|
| `LR-TG` | background drawn in proportion to population (target-group background) |
| `LR-L` | lithological groups as one-hot covariates instead of the ordinal score |
| `LR-B` | log population as a reporting-bias covariate, held at its mean when mapping |
| `PROM-lrb` (`SAW-lrb`, `TOPSIS-lrb`) | MCDM with weights from the `LR-B` criterion coefficients |

### 2.2 Training under positional uncertainty (`positional`)
Step 7c fits logistic regression in four ways that differ only in how the accuracy radius
of each training event is used, on the folds, backgrounds and evaluation replicates of the
main validation (so `LR`, `LR-S` and `LR-B` reproduce `validation_summary.csv` exactly):

| Model | Training |
|---|---|
| `LR` | presence at the reported cell |
| `LR-S` | presence at the reported cell, criteria replaced by focal means over `support_radius_km` |
| `LR-MC` | Monte Carlo multiple relocation: `mc_relocations` catalogues with every event drawn uniformly among the cells of its accuracy disk; mean of the linear predictors |
| `LR-EM` | location-error EM: every disk cell is a weighted presence, weights proportional to the fitted intensity, iterated to convergence (`em_tol`, `em_max_iter`) |
| `LR-B-MC`, `LR-B-EM` | the same with the reporting-bias covariate of `LR-B` (E step uses intensity × reporting effort) |

Candidate cells are restricted to the training region of each fold. `positional.simulation`
repeats the comparison on synthetic catalogues with known positions (true AUC, coefficient
recovery; `LR*`, `LR-B*` = fitted to the true positions).

### 2.3 Validation protocols
* **P1** – area-based AUC (mean within-fold percentile) at reported event cells.
* **P2** – the same, averaged over relocations of each event inside its accuracy disk
  (uniform prior; sensitivity to radii > 10 km and to a population-weighted prior). A relocated
  position outside the event's test fold is scored *fold-consistently*: by the model of the
  event's fold and against the cells of that fold (release ≥ 1.2; the older, unconstrained values
  are kept in the `*_unconstrained` columns).
* **Ensembles** – `validation.ensembles` defines named ensembles (mean percentile of members);
  they are cross-validated like any configuration. `priority.hazard_ensemble` names the
  operational hazard map.
* **Continuous Boyce index** (`cbi_*`) and the share of events in the top 20 % of the
  (weighted) area (`capture_*`) complement the AUC.
* **Target-group AUC (TG)** – percentiles weighted by `(pop + 1) ** target_group_gamma`, i.e.
  events are compared with a background drawn where events are likely to be *reported*.
* **Two-stage intervals** – spatial-block bootstrap of events × relocation draw, for every
  model and for paired differences (`validation_pairs.csv`).

### 2.4 Reporting share tested against independent records (`effort`)
Requires `paths.unit_counts` (records per administrative unit that do not pass through the
catalogue's reporting process). The catalogue intensity `log mu = z.beta + gamma log(1 + pop)`
is split into occurrence `lambda(s) = exp(z.beta + (1 - s) gamma log(1 + pop))` and reporting
effort `d(s) = (1 + pop)^(s gamma)`; the share `s` is estimated by the profile likelihood of the
unit counts, calibrated by parametric bootstrap (`calibration_shares`, `calibration_reps`) for the
attenuation caused by positional error, and checked with location-error-EM coefficients
(`em_check`). The step also sweeps the effort-adjusted AUC (background `(1 + pop)^(s gamma)`, and the
map `LR-B(s)`) over `s` with two-stage intervals of key pairs and break-even shares, and scores
every configuration by its agreement with the independent records beyond exposure.

### 2.5 Known truths the models do not share (`misspecified`)
Seven data-generating processes (G0 reporting effort = population; G1 nonlinear hazard; G2 effort
from media proximity and built-up land; G3 anthropogenic hazard without reporting bias; G4 mixed at
the estimated share; G5 latent Gaussian field; G6 independent records that also depend on
population) with synthetic village records; conventional, target-group and effort-adjusted AUC are
judged by their rank correlation with the true AUCs, pair ordering and regret.

### 2.6 Cross-validation design (`cv_design`)
The complete validation is repeated for the designs in `cv_design.schemes` (`main` re-uses the
main folds; `block` with `block_km`, optional `buffer_km`; `random`), each with `repeats` fold
assignments. Criterion variogram ranges are reported for orientation.

## 3. Commands

| Command | Purpose |
|---|---|
| `trace-ls run --config C [--out D] [--force]` | full workflow |
| `trace-ls verify --ledger L [--base B] [--expected-head H] [--reexecute C]` | chain, artefacts, anchor and re-execution checks; exit code 1 on failure |
| `trace-ls verify-proof P --ledger L [--expected-head H]` | verify one regency or cell inclusion proof against the ledger block that committed it |
| `trace-ls prove-cell --run D --cell ID [--out F]` | issue the inclusion proof of one grid cell |
| `trace-ls export-prov --ledger L --out F` | export the ledger as W3C PROV-JSON |
| `trace-ls timestamp-query --ledger L --out F.tsq` | RFC 3161 time-stamp request over the ledger head |
| `trace-ls timestamp-verify --ledger L --tsr F.tsr --ca CA.pem [--untrusted TSA.pem]` | verify the time-stamp response |
| `trace-ls simulate --run D --config C [--reps N] [--gamma G]` | known-truth experiment on an existing run |
| `trace-ls tamper-test --run D` | controlled tampering experiment (scratch copies only) |
| `trace-ls benchmark --out D` | data-independent performance benchmarks |
| `trace-ls anchor-payload --ledger L` | print the 32-byte head for anchoring |
| `trace-ls demo --dir D` | synthetic end-to-end example |

Ledger paths are stored relative to the working directory: run and verify from the
same directory (or pass `--base`). `verifier/verify.html` checks a proof, the ledger chain
and the published head in any web browser, without installing anything.

## 4. Outputs (in `paths.out_dir`)

| File | Content |
|---|---|
| `ledger.jsonl`, `ledger_head.json` | provenance ledger; head hash and Merkle roots to anchor |
| `criteria_matrix.csv`, `criteria_qa.json` | valid cells and criteria; projection check, masks, fallbacks |
| `events.csv`, `inventory_*` | retained events, lineage links, merge decisions, audit |
| `weights.json` | expert, entropy, CRITIC weights; PROMETHEE thresholds; B0 scheme |
| `cell_folds.csv`, `background_cells*.csv` | spatial blocks, folds, uniform and target-group backgrounds |
| `susceptibility_maps.csv`, `full_fit_models.json` | percentile maps of all models and ensembles; standardised coefficients |
| `validation_summary.csv` | P1, P2, TG and two-stage AUCs, P(best) per model |
| `validation_pairs.csv` | paired differences with two-stage intervals (all events, strata, TG) |
| `validation_accuracy_strata.csv`, `validation_p2_priors.csv` | strata by accuracy radius; P2 prior sensitivity |
| `promethee_thresholds.csv` | PROMETHEE threshold sensitivity |
| `simulation/sim_*.csv`, `sim_meta.json` | known-truth experiment |
| `positional/pos_validation_*.csv`, `pos_coefficients.json` | training under positional uncertainty: AUCs, paired differences, coefficients, EM convergence |
| `positional/pos_sim_*.csv`, `pos_sim_meta.json` | its known-truth test (true AUC, coefficient recovery) |
| `effort/attribution_*`, `effort/share_sweep_*`, `effort/external_agreement.csv` | reporting share (profile, calibration, bootstrap, leave-one-out, EM check), effort-adjusted sweep and break-even shares, agreement with independent records |
| `misspecified/misspec_*` | known truths with seven data-generating processes: protocol fidelity, pair ordering, regret, estimated shares |
| `cv_design/*` | validation under other cross-validation designs; variogram ranges |
| `sensitivity_*.csv` | weight Monte Carlo cell statistics, validated AUC distributions (P1, P2, TG), regency rank intervals |
| `priority_units.csv`, `priority_external_check.json` | regency/city priorities; external check with baselines and Poisson count model |
| `proofs/unit_<code>.json` | Merkle inclusion proof for each regency/city record |
| `fig3`–`fig6`, `fig8`–`fig10`, `figS_cv_design` (.png/.pdf) | figures generated from the registered outputs |
| `run_summary.json` | timings and provenance overhead |

## 5. Hashing and determinism
All JSON is canonicalised with RFC 8785 (JCS: keys sorted by UTF-16 code units, ECMAScript
number format, UTF-8) before SHA-256, so digests can be recomputed in any language;
`verifier/verify-core.js` does it with `JSON.stringify`. Merkle leaves are `H(0x00‖record)`
and internal nodes `H(0x01‖left‖right)` (RFC 6962 domain separation). Files are written with
UTF-8 and LF line endings on every platform.

Given the same inputs, configuration, package version and platform, all data outputs are
bit-identical (verified by `verify --reexecute`; `run_summary.json` and figures are
excluded because they contain timings or renderer metadata). Random numbers come from
independent streams spawned from `seed`, so changing one analysis does not change the
random numbers of another.

## 6. Troubleshooting
* *Earth Engine "User memory limit exceeded"* – raise `tileScale` to 16 in the GEE script.
* *Grid is not regular* – check that `grid.cell_size_m` equals the export cell size.
* *Events outside study area* – increase `inventory.max_snap_distance_m` only if events
  lie on the coastline; otherwise they are outside the province and are reported in the audit.
* *`material` uses the soil fallback* – lithology covers less than `min_valid_fraction` of the
  study area; check which regencies lack a shapefile in `criteria_qa.json`.
