"""Provenance interoperability: cell proofs, W3C PROV export and RFC 3161 time-stamps."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .ledger import load_blocks
from .merkle import MerkleTree

# ---------------------------------------------------------------- cell proofs
def prove_cell(run_dir: str | Path, cell_id: str, out: Optional[str | Path] = None) -> dict:
    """Build the inclusion proof of one grid cell from the files of a run.

    The cell records are rebuilt from ``susceptibility_maps.csv`` and
    ``criteria_matrix.csv`` exactly as the pipeline committed them; the rebuilt
    root must equal the root stored in the ``susceptibility`` ledger block,
    otherwise the files no longer match the ledger and no proof is issued.
    """
    from .pipeline import cell_records

    run = Path(run_dir)
    maps = pd.read_csv(run / "susceptibility_maps.csv")
    cm = pd.read_csv(run / "criteria_matrix.csv", usecols=["cell_id", "x_m", "y_m"])
    if not (maps["cell_id"].to_numpy() == cm["cell_id"].to_numpy()).all():
        raise ValueError("cell order of susceptibility_maps.csv and criteria_matrix.csv differs")
    recs = cell_records(maps, cm)
    tree = MerkleTree.from_records(recs)
    block = next(b for b in load_blocks(run / "ledger.jsonl") if b["step"] == "susceptibility")
    if tree.root != block["merkle_roots"].get("cells"):
        raise ValueError("rebuilt cell root differs from the ledger: run files were modified")
    idx = np.nonzero(maps["cell_id"].to_numpy() == cell_id)[0]
    if idx.size != 1:
        raise KeyError(f"cell {cell_id!r} not found")
    i = int(idx[0])
    doc = {"unit": cell_id, "record": recs[i], "proof": tree.proof(i), "root": tree.root,
           "ledger_step": "susceptibility", "root_key": "cells", "n_leaves": tree.n_leaves,
           "how_to_verify": "trace-ls verify-proof <this file> --ledger ledger.jsonl [--expected-head H]"}
    if out:
        Path(out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return doc


# ---------------------------------------------------------------- W3C PROV
def export_prov(ledger_path: str | Path, namespace: str = "https://w3id.org/trace-ls#") -> dict:
    """Serialise a ledger as a PROV-JSON document (W3C PROV-DM).

    Steps become ``prov:Activity``, artefacts ``prov:Entity`` (identified by path
    and SHA-256 digest), the package version and code digest a
    ``prov:SoftwareAgent``.  Relations: used, wasGeneratedBy, wasAssociatedWith
    and wasInformedBy (block k informed by block k-1).  Ledger hashes and Merkle
    roots are kept as attributes, so the export is lossless with respect to the
    information needed for verification.
    """
    blocks = load_blocks(ledger_path)
    doc = {"prefix": {"tls": namespace, "prov": "http://www.w3.org/ns/prov#",
                      "xsd": "http://www.w3.org/2001/XMLSchema#"},
           "entity": {}, "activity": {}, "agent": {}, "used": {}, "wasGeneratedBy": {},
           "wasAssociatedWith": {}, "wasInformedBy": {}}

    def ent_id(a: dict) -> str:
        return f"tls:artefact/{a['path']}@{a['sha256'][:16]}"

    agents = {}
    prev_act = None
    for b in blocks:
        act = f"tls:block/{b['index']}-{b['step']}"
        code = b.get("code", {})
        ag = f"tls:software/{code.get('package', 'trace_ls')}-{code.get('version', '?')}-{code.get('source_sha256', '')[:16]}"
        if ag not in agents:
            agents[ag] = {"prov:type": {"$": "prov:SoftwareAgent", "type": "xsd:QName"},
                          "tls:version": code.get("version"), "tls:source_sha256": code.get("source_sha256")}
        doc["activity"][act] = {"prov:startTime": b["timestamp"], "prov:endTime": b["timestamp"],
                                "prov:label": b.get("description", b["step"]),
                                "tls:step": b["step"], "tls:index": b["index"],
                                "tls:block_hash": b["block_hash"], "tls:prev_hash": b["prev_hash"],
                                "tls:params_sha256": b["params_sha256"],
                                **{f"tls:merkle_root_{k}": v for k, v in b.get("merkle_roots", {}).items()}}
        doc["wasAssociatedWith"][f"_:assoc{b['index']}"] = {"prov:activity": act, "prov:agent": ag}
        for j, a in enumerate(b.get("inputs", [])):
            e = ent_id(a)
            doc["entity"].setdefault(e, {"prov:label": a["path"], "tls:sha256": a["sha256"],
                                         "tls:bytes": a["bytes"], "tls:kind": a.get("kind", "data")})
            doc["used"][f"_:u{b['index']}_{j}"] = {"prov:activity": act, "prov:entity": e}
        for j, a in enumerate(b.get("outputs", [])):
            e = ent_id(a)
            doc["entity"].setdefault(e, {"prov:label": a["path"], "tls:sha256": a["sha256"],
                                         "tls:bytes": a["bytes"], "tls:kind": a.get("kind", "data")})
            doc["wasGeneratedBy"][f"_:g{b['index']}_{j}"] = {"prov:entity": e, "prov:activity": act,
                                                             "prov:time": b["timestamp"]}
        if prev_act is not None:
            doc["wasInformedBy"][f"_:i{b['index']}"] = {"prov:informed": act, "prov:informant": prev_act}
        prev_act = act
    doc["agent"] = agents
    return doc


def check_prov_json(doc: dict) -> list:
    """Structural checks of a PROV-JSON document (referential integrity)."""
    errs = []
    ents, acts, ags = set(doc.get("entity", {})), set(doc.get("activity", {})), set(doc.get("agent", {}))
    for rid, r in doc.get("used", {}).items():
        if r["prov:activity"] not in acts or r["prov:entity"] not in ents:
            errs.append(f"used {rid}")
    for rid, r in doc.get("wasGeneratedBy", {}).items():
        if r["prov:activity"] not in acts or r["prov:entity"] not in ents:
            errs.append(f"wasGeneratedBy {rid}")
    for rid, r in doc.get("wasAssociatedWith", {}).items():
        if r["prov:activity"] not in acts or r["prov:agent"] not in ags:
            errs.append(f"wasAssociatedWith {rid}")
    for rid, r in doc.get("wasInformedBy", {}).items():
        if r["prov:informed"] not in acts or r["prov:informant"] not in acts:
            errs.append(f"wasInformedBy {rid}")
    return errs


# ---------------------------------------------------------------- RFC 3161 time-stamps
def _openssl() -> str:
    exe = shutil.which("openssl")
    if not exe:
        raise RuntimeError("openssl not found")
    return exe


def timestamp_query(head_hex: str, out_tsq: str | Path) -> Path:
    """RFC 3161 time-stamp request over the 32-byte ledger head itself.

    Send it to any RFC 3161 authority, e.g.
    ``curl -H 'Content-Type: application/timestamp-query' --data-binary @head.tsq
    https://freetsa.org/tsr -o head.tsr``.
    """
    head_hex = head_hex.lower().removeprefix("0x")
    if len(head_hex) != 64:
        raise ValueError("head must be a SHA-256 hex digest")
    subprocess.run([_openssl(), "ts", "-query", "-digest", head_hex, "-sha256", "-cert",
                    "-out", str(out_tsq)], check=True, capture_output=True)
    return Path(out_tsq)


def timestamp_verify(head_hex: str, tsr: str | Path, ca_file: str | Path,
                     untrusted: Optional[str | Path] = None) -> dict:
    """Verify an RFC 3161 response against the ledger head and the TSA certificates."""
    head_hex = head_hex.lower().removeprefix("0x")
    cmd = [_openssl(), "ts", "-verify", "-digest", head_hex, "-in", str(tsr), "-CAfile", str(ca_file)]
    if untrusted:
        cmd += ["-untrusted", str(untrusted)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    info = subprocess.run([_openssl(), "ts", "-reply", "-in", str(tsr), "-text"],
                          capture_output=True, text=True).stdout
    gen = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("Time stamp:")), None)
    tsa = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("TSA:")), None)
    return {"ok": r.returncode == 0 and "Verification: OK" in (r.stdout + r.stderr),
            "time": gen, "tsa": tsa, "openssl": (r.stdout + r.stderr).strip()}
