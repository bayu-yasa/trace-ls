# TRACE-LS tutorial

## A. Ten-minute tour with synthetic data
```bash
trace-ls demo --dir demo
cd demo
trace-ls verify --ledger outputs/ledger.jsonl            # "ok": true
```
Open `outputs/validation_summary.csv`: one row per model with `auc_P1` (events at reported
coordinates), `auc_P2_mean/lo/hi` (events relocated inside their accuracy disks),
`auc_TG_*` (target-group AUC: background weighted by population) and `auc_2s_*`
(two-stage interval: spatial-block bootstrap × relocation). If conventional and
target-group AUCs rank the models differently, the catalogue's reporting bias is driving
the comparison (section F).

## B. Verify one regency's priority without the rest of the data
```bash
trace-ls verify-proof outputs/proofs/unit_101.json --ledger outputs/ledger.jsonl \
    --expected-head $(trace-ls anchor-payload --ledger outputs/ledger.jsonl | cut -c3-)
```
The proof contains the regency record, ~log2(n) sibling hashes and the Merkle root.
`proof_ok` recomputes the root; `chain_ok` re-hashes the ledger; `root_in_ledger_block`
checks that the root was committed by the `priority` block; `anchor_ok` compares the ledger
head with the published one. Change any number in the record and the proof fails.

The same check runs in a browser: open `verifier/verify.html`, choose the proof and the
ledger and paste the published head. Nothing is uploaded.

## C. Prove the value of one grid cell
```bash
trace-ls prove-cell --run outputs --cell c0001234 --out cell.json
trace-ls verify-proof cell.json --ledger outputs/ledger.jsonl
```
The cell record (percentiles of every model and the cell's metric coordinates) is
rebuilt from the run files; if those files no longer reproduce the root stored in the
`susceptibility` block, no proof is issued.

## D. See tampering being detected and localised
```bash
trace-ls tamper-test --run outputs
```
Each scenario edits a scratch copy (inputs, configuration, outputs, ledger blocks, a proof).
Note the scenario *"Suffix rewritten and re-chained (no anchor)"*: an adversary who rewrites
the ledger tail and recomputes all later hashes is **not** detectable locally; it is detected
once the head has been anchored externally (`--expected-head`). This is why the head should
be time-stamped (section G) when results are published.

## E. Export provenance for other tools
```bash
trace-ls export-prov --ledger outputs/ledger.jsonl --out prov.json
```
Steps become `prov:Activity`, artefacts `prov:Entity` (path + SHA-256), the package version
a `prov:SoftwareAgent`; block hashes and Merkle roots are kept as attributes. The file can
be loaded by PROV tooling or packaged in an RO-Crate.

## F. Check whether reporting bias drives the model comparison
The known-truth experiment (`simulation` in the configuration) draws synthetic catalogues
on the real grid from a hazard and a reporting effort calibrated on your catalogue, then
degrades them with your catalogue's accuracy radii. Compare in
`outputs/simulation/sim_ranking_fidelity.csv` how often each protocol ranks maps as the
truth does, and in `sim_lr_coefficients_summary.csv` whether LR coefficients keep their
true sign. In the West Java reference run, uniform-background LR reversed the land-cover effect
and conventional AUC reversed the ranking of maps; LR-B and the target-group AUC did not.

## F2. Should positional uncertainty enter training?
With `positional.enabled: true` the run compares LR trained at reported cells, on spatially
averaged criteria (`LR-S`), by Monte Carlo multiple relocation (`LR-MC`) and by
location-error EM (`LR-EM`), with and without the reporting-bias covariate. Read
`outputs/positional/pos_validation_summary.csv` (cross-validated AUCs) next to
`pos_sim_summary.csv` (true AUC in the known-truth test): a training strategy that scores
higher under conventional AUC but not under the true AUC is rewarded for smoothness, not skill.

## G. Time-stamp the result (RFC 3161)
```bash
trace-ls timestamp-query --ledger outputs/westjava/ledger.jsonl --out head.tsq
curl -H "Content-Type: application/timestamp-query" --data-binary @head.tsq \
     https://freetsa.org/tsr -o head.tsr
curl -O https://freetsa.org/files/cacert.pem -O https://freetsa.org/files/tsa.crt
trace-ls timestamp-verify --ledger outputs/westjava/ledger.jsonl --tsr head.tsr \
     --ca cacert.pem --untrusted tsa.crt
```
Only the 32-byte digest leaves your machine. Archive `head.tsr` with the release; any
reader can then prove that the ledger existed, unchanged, at the time-stamp. On-chain
anchoring (`scripts/anchor_web3.py`, `contracts/ProvenanceAnchor.sol`) is an alternative.

## H. Change the expert weights and compare runs
Edit `weights.expert` in a copy of the configuration and run into a new directory:
```bash
trace-ls run --config demo_config_alt.yaml --out outputs_alt
```
The two ledgers differ from the `register_inputs` block onwards (configuration digest), and
`priority_units.csv` shows the effect on regency ranks. `sensitivity_unit_ranks.csv` already
reports how much ranks move under random weight perturbations.

## I. Use your own region
1. Adapt `gee/trace_ls_extract_westjava.js` (`CFG.province`, `CFG.crs`, `CFG.adminAsset`).
2. Prepare lithology (`scripts/prepare_lithology.py`) or rely on the soil-clay fallback.
3. Copy `config/westjava.yaml`, set `grid.utm_zone`/`utm_south`, input paths and weights.
4. If your inventory has other columns, use `adapter: generic` with a `columns:` mapping.
