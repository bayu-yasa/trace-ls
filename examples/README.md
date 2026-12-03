# Examples

All examples run without any download (synthetic data) or with the archived reference files.

## 1. Synthetic end-to-end run (about one minute)
```bash
trace-ls demo --dir demo                     # synthetic grid, catalogues and counts; full workflow
trace-ls verify --ledger demo/outputs/ledger.jsonl --base demo
trace-ls tamper-test --run demo/outputs --base demo
trace-ls simulate --run demo/outputs --config demo/demo_config.yaml --reps 20
```

## 2. Verify a published West Java record (no data needed)
```bash
H=9331c810002df212410045835659b4f339012bc9df26f6ac01d8f68f4d8cf034
trace-ls verify-proof results/westjava_reference/proofs/unit_8.json \
    --ledger results/westjava_reference/ledger.jsonl --expected-head $H          # Kab. Garut
trace-ls verify-proof results/westjava_reference/proofs/cell_c0064940.json \
    --ledger results/westjava_reference/ledger.jsonl --expected-head $H          # one grid cell
trace-ls timestamp-verify --ledger results/westjava_reference/ledger.jsonl \
    --tsr results/westjava_reference/ledger_head.tsr --ca results/westjava_reference/freetsa_cacert.pem
```
Or open `verifier/verify.html` in a browser, choose `unit_8.json` and `ledger.jsonl`, and paste the head.

## 3. Export provenance
```bash
trace-ls export-prov --ledger results/westjava_reference/ledger.jsonl --out prov.json
```

## 4. Reproduce the West Java run
See the main `README.md` ("Reproducing the West Java results"); the archived inputs and outputs are on Zenodo (https://doi.org/10.5281/zenodo.24590819).
