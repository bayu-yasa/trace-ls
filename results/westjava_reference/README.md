# West Java reference run (paper)

Outputs of `trace-ls run --config config/westjava.yaml` (TRACE-LS 1.0.1) on the inputs listed in
`data/README.md`. Ledger head:

    018e86f1412046851bfd6bb086c371ea71f2c88853f7a6f0bc1f4f18b11461fa

The head was time-stamped by FreeTSA (RFC 3161) on 3 October 2026, 05:01:01 UTC
(`ledger_head.tsq` request, `ledger_head.tsr` response, `freetsa_cacert.pem` root certificate).
Large outputs (criterion matrix, cell maps, sensitivity cells, simulation replicates) are archived
with the input grid on Zenodo; the files here suffice to check the chain, the time-stamp, the
regency proofs and the values reported in the manuscript.

```bash
H=018e86f1412046851bfd6bb086c371ea71f2c88853f7a6f0bc1f4f18b11461fa
trace-ls verify --ledger results/westjava_reference/ledger.jsonl --chain-only --expected-head $H
trace-ls timestamp-verify --ledger results/westjava_reference/ledger.jsonl \
    --tsr results/westjava_reference/ledger_head.tsr --ca results/westjava_reference/freetsa_cacert.pem
trace-ls verify-proof results/westjava_reference/proofs/unit_8.json \
    --ledger results/westjava_reference/ledger.jsonl --expected-head $H      # Kab. Garut
```
The same proof can be checked in a browser with `verifier/verify.html`.

| File | Content |
|---|---|
| `ledger.jsonl`, `ledger_head.json` | provenance ledger (13 blocks) and head with Merkle roots |
| `ledger_head.tsq/.tsr`, `freetsa_cacert.pem` | RFC 3161 time-stamp of the head |
| `provenance_prov.json` | W3C PROV-JSON export of the ledger |
| `tamper_tests.csv` | controlled manipulation experiment (Table 6) |
| `validation_*.csv`, `promethee_thresholds.csv` | Table 4 and Fig. 6 values |
| `simulation/` | known-truth experiment summaries (Fig. 4) |
| `priority_units.csv`, `priority_external_check.json`, `sensitivity_unit_ranks.csv` | Table 5, Fig. 7 |
| `proofs/unit_<code>.json` | inclusion proofs of the 27 regency/city records |
| `shp_sha256.txt` | SHA-256 of the 27 GeoMap shapefile archives used for lithology |

Re-execution from the recorded configuration reproduced all 31 data outputs bit for bit
(`trace-ls verify --reexecute config/westjava.yaml`).
