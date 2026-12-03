# TRACE-LS

**Verifiable and bias-aware multi-criteria landslide susceptibility mapping from global landslide catalogues.**

TRACE-LS turns gridded landslide criteria and report-based landslide catalogues into
cell-level susceptibility maps and regency/city mitigation priorities, makes every result
*verifiable*, and validates the maps in a way that is robust to how such catalogues are made:

* **Provenance ledger** – each workflow step appends a block (inputs, parameters, code
  digest, outputs, Merkle roots, previous-block hash) to an append-only JSON-Lines ledger,
  hashed with SHA-256 over RFC 8785 canonical JSON. Any later change to data, parameters,
  outputs or block order is detected and localised. The 32-byte head is time-stamped with
  RFC 3161 (`trace-ls timestamp-query/-verify`); the ledger exports to W3C PROV-JSON.
* **Per-cell and per-unit inclusion proofs** – every grid cell and every regency record is
  committed in a Merkle tree; one record is verified with ⌈log2 n⌉ hashes, on the command
  line or in any browser (`verifier/verify.html`, no installation).
* **Bias-aware validation** – positional-accuracy radii are propagated by Monte Carlo
  relocation, scored fold-consistently (a relocated event is never scored by a model fitted to
  it); maps are also scored with a *target-group AUC* (background weighted by population, i.e.
  reporting effort) and the continuous Boyce index; logistic regression with a reporting-bias
  covariate (`LR-B`), MCDA weights derived from it (`PROM-lrb`) and cross-validated hazard
  ensembles; two-stage (spatial-block bootstrap × relocation) intervals for every model and
  paired difference.
* **Reporting share tested against independent records** – the share of the catalogue's
  population gradient that is reporting effort rather than occurrence is estimated from
  independent unit records (administrative village counts in West Java), calibrated for
  positional error, and the validation is swept over it (`effort` step).
* **Known truths the models do not share** – seven data-generating processes (nonlinear hazard,
  effort not driven by population, anthropogenic hazard, latent field, exposure-dependent
  records, ...) test the validation protocols (`misspecified` step); the validation is also
  repeated for other cross-validation designs (`cv_design` step).
* **Training under positional uncertainty** – logistic regression at reported cells, on
  spatially averaged criteria, by Monte Carlo multiple relocation and by location-error EM
  (with and without bias control), compared on the same folds and in a known-truth test.
* **Known-truth experiment** – synthetic catalogues drawn on the real grid from a hazard and
  a reporting effort calibrated on the catalogue itself show whether a validation protocol
  recovers the true ranking of maps (`trace-ls simulate`).
* **Exact grid-scale PROMETHEE II** – net flows in O(m n log n) (Calders & Van Assche, 2018),
  so outranking and its threshold sensitivity run on 10^5–10^6 cells; SAW, TOPSIS and
  logistic regression with expert, entropy, CRITIC and LR-derived weights are included.
* **Weight uncertainty** – Dirichlet Monte Carlo yields P(top 20 %) maps and rank intervals.

The reference application is West Java, Indonesia (500 m grid, NASA GLC + UGLC inventories,
1:100,000 geological map of Badan Geologi).

## Installation

```bash
git clone https://github.com/bayu-yasa/trace-ls.git
cd trace-ls
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```
Requirements: Python ≥ 3.10; numpy, pandas, scipy, scikit-learn, matplotlib, pyyaml; OpenSSL for
time-stamps; Node ≥ 18 only for the JavaScript verifier tests. No GDAL/PROJ is needed: the UTM
projection and the shapefile reader are implemented in the package. A `Dockerfile` reproduces the
reference environment (`docker build -t trace-ls .`).
A run on the West Java grid (~1.4 × 10^5 cells) needs < 4 GB RAM and a few minutes on a laptop.

## Quick start (synthetic data, 1 minute)

```bash
trace-ls demo --dir demo                 # generates SYNTHETIC data and runs everything
trace-ls verify --ledger demo/outputs/ledger.jsonl --base demo
trace-ls verify-proof demo/outputs/proofs/unit_101.json --ledger demo/outputs/ledger.jsonl
trace-ls tamper-test --run demo/outputs --base demo
python -m unittest discover -s tests     # 46 tests (also run by CI on Linux, Windows, macOS)
```
The synthetic data contain **no real observations**; they exist only for testing.

## Reproducing the West Java results

1. **Criteria grid** – run `gee/trace_ls_extract_westjava.js` in the Earth Engine Code
   Editor; download the three CSV exports into `data/`.
2. **Lithology** – download the GeoMap shapefiles of the 27 regencies/cities
   (https://geologi.esdm.go.id/geomap) into one folder and run
   `python scripts/prepare_lithology.py SHP_DIR data/trace_ls_grid_partA_terrain_500m.csv data/trace_ls_grid_partC_litho_500m.csv --scores config/lithology_scores.csv`
   (SHA-256 of the 27 archives used in the paper: `results/westjava_reference/shp_sha256.txt`).
3. **Inventories** – `python scripts/prepare_inputs.py Dataset_Publik_Disertasi_Longsor_Jawa_Barat.xlsx data/`
4. **Independent regency counts** – `data/dpmd_landslide_counts.csv` (included) sums the
   DPMD Jawa Barat village landslide records for 2019–2024 (Open Data Jawa Barat, retrieved
   1 October 2026) per regency/city; the per-year file is
   `data/dpmd_landslide_village_counts_by_year.csv`. Any table with columns
   `kabupaten_kota,n_events` can be used instead.
5. **Everything in one command** – `python scripts/run_all.py config/westjava.yaml`
   (runs the workflow, verification with re-execution, the tamper experiment, the
   benchmarks and writes `outputs/westjava/manuscript_values.md`). The individual steps are:
   * `trace-ls run --config config/westjava.yaml`
   * `trace-ls verify --ledger outputs/westjava/ledger.jsonl --reexecute config/westjava.yaml --report outputs/westjava/verify_report.json`
   * `trace-ls tamper-test --run outputs/westjava`
   * `trace-ls benchmark --out outputs/benchmark`
   * `python scripts/report_values.py outputs/westjava outputs/benchmark`
6. **Time-stamp** – `trace-ls timestamp-query --ledger outputs/westjava/ledger.jsonl --out head.tsq`,
   send `head.tsq` to an RFC 3161 authority (see `docs/TUTORIAL.md`, section G) and verify with
   `trace-ls timestamp-verify`. On-chain anchoring (`scripts/anchor_web3.py`) is an alternative.

`results/benchmark_reference/` contains the benchmark results reported in the paper
(2-vCPU Intel Xeon 2.10 GHz, Python 3.11, NumPy 2.4; benchmarks unchanged since 1.0.1), and `results/westjava_reference/`
the ledger, verification report, RFC 3161 time-stamp, PROV export, tamper experiment, summary
tables and figures of the West Java run reported in the paper (ledger head `9331c810…cf034`, release 1.2.0; earlier
releases: 1.1.0 `a34fae3d…40836`, 1.0.1 `018e86f1…461fa`). Re-running steps 1–4 with the
archived input files reproduces these digests.

See `docs/USER_GUIDE.md` (inputs, outputs, options) and `docs/TUTORIAL.md` (worked examples).

## Repository layout

| Path | Content |
|---|---|
| `src/trace_ls/` | package (hashing, ledger, merkle, provenance, geo, inventory, criteria, mcdm, weights, models, validation, simulation, sensitivity, priority, figures, pipeline, tamper, benchmark, cli) |
| `verifier/` | stand-alone browser verifier (HTML + dependency-free JavaScript) |
| `gee/` | Earth Engine extraction script |
| `config/westjava.yaml` | all parameters of the reference application |
| `contracts/`, `scripts/anchor_web3.py` | optional on-chain anchoring |
| `scripts/` | input preparation (inventories, lithology) and manuscript value report |
| `Dockerfile`, `.github/workflows/ci.yml` | reproducible environment; tests on Linux, Windows and macOS |
| `tests/` | unit and end-to-end tests |
| `docs/` | user guide and tutorial |

## Licence and citation
MIT licence (see `LICENSE`). Please cite the article and the archived release (`CITATION.cff`).
