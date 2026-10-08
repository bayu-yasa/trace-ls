"""Append-only, hash-chained provenance ledger.

Each pipeline step appends one *block* to a JSON-Lines file.  A block records
what the step consumed (input files and their SHA-256 digests), how it was
configured (canonical parameters), which code ran (digest of the package
source), what it produced (output digests and Merkle roots of per-unit result
sets) and the hash of the previous block.  The block hash covers all of these
fields, so any later change to an artefact, a parameter or the block order is
detectable and can be localised to the first inconsistent block.

The ledger is deliberately storage-agnostic: the head hash (or any Merkle
root) can be anchored on a public blockchain through a minimal smart
contract (see ``contracts/ProvenanceAnchor.sol``) or a timestamping service,
but verification never requires network access.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from . import __version__
from .hashing import HashTimer, canonical_json, sha256_bytes, sha256_file, sha256_json
from .merkle import verify_record_proof

GENESIS_PREV = "0" * 64


def code_digest() -> dict:
    """SHA-256 over the sorted source files of the installed package.

    Scripts and Earth Engine code that run outside the package are registered
    as ``source`` artefacts of the first block instead (see ``paths.sources``).
    """
    pkg_dir = Path(__file__).resolve().parent
    files = sorted(pkg_dir.glob("*.py"))
    h = []
    for f in files:
        h.append(f.name + ":" + sha256_bytes(f.read_bytes()))
    return {"package": "trace_ls", "version": __version__,
            "source_sha256": sha256_bytes("\n".join(h).encode()),
            "n_source_files": len(files)}


def environment_info() -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "processor": platform.processor()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "yaml"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "unknown")
        except ImportError:  # pragma: no cover
            info[mod] = None
    return info


@dataclass
class Artefact:
    path: str          # path relative to the ledger base directory
    sha256: str
    bytes: int
    kind: str = "data"  # data | config | figure | table | proof

    def as_dict(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "bytes": self.bytes,
                "kind": self.kind}


class Ledger:
    """Hash-chained ledger stored as JSON Lines."""

    def __init__(self, path: str | Path, base_dir: str | Path,
                 deterministic_time: bool = False):
        self.path = Path(path)
        self.base_dir = Path(base_dir).resolve()
        self.blocks: list[dict] = []
        self.timer = HashTimer()
        self.deterministic_time = deterministic_time
        # one code digest per run: computed once, so that every block of a run refers to
        # the same code state even if files are edited while the run is executing
        self.code = code_digest()
        if self.path.exists():
            self.blocks = load_blocks(self.path)

    # ------------------------------------------------------------------ utils
    def _rel(self, p: str | Path) -> str:
        p = Path(p).resolve()
        try:
            return p.relative_to(self.base_dir).as_posix()
        except ValueError:
            return p.as_posix()

    def artefact(self, p: str | Path, kind: str = "data") -> Artefact:
        p = Path(p)
        return Artefact(self._rel(p), sha256_file(p, self.timer), p.stat().st_size, kind)

    def _now(self) -> str:
        if self.deterministic_time:
            return "1970-01-01T00:00:00Z"
        return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    @property
    def head(self) -> str:
        return self.blocks[-1]["block_hash"] if self.blocks else GENESIS_PREV

    # ----------------------------------------------------------------- append
    def append(self, step: str, description: str = "", params: Optional[dict] = None,
               inputs: Iterable[Artefact] = (), outputs: Iterable[Artefact] = (),
               merkle_roots: Optional[dict] = None, summary: Optional[dict] = None) -> dict:
        params = params or {}
        block = {
            "index": len(self.blocks),
            "timestamp": self._now(),
            "step": step,
            "description": description,
            "code": self.code,
            "params": params,
            "params_sha256": sha256_json(params),
            "inputs": [a.as_dict() for a in inputs],
            "outputs": [a.as_dict() for a in outputs],
            "merkle_roots": merkle_roots or {},
            "summary": summary or {},
            "prev_hash": self.head,
        }
        block["block_hash"] = block_hash(block)
        self.blocks.append(block)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(canonical_json(block) + "\n")
        return block

    def genesis(self, run_meta: dict) -> dict:
        if self.blocks:
            raise RuntimeError("ledger already initialised")
        meta = dict(run_meta)
        meta["environment"] = environment_info()
        return self.append("genesis", "run metadata and software environment", params=meta)

    def write_head(self, path: str | Path) -> None:
        """Write the head hash and Merkle roots (the values one would anchor)."""
        roots = {}
        for b in self.blocks:
            for k, v in b.get("merkle_roots", {}).items():
                roots[f"{b['step']}:{k}"] = v
        payload = {"ledger_head": self.head, "n_blocks": len(self.blocks),
                   "merkle_roots": roots}
        Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8", newline="\n")


def block_hash(block: dict) -> str:
    body = {k: v for k, v in block.items() if k != "block_hash"}
    return sha256_json(body)


def load_blocks(path: str | Path) -> list[dict]:
    blocks = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                blocks.append(json.loads(line))
    return blocks


# ---------------------------------------------------------------- verification
def verify_ledger(path: str | Path, base_dir: str | Path, check_files: bool = True,
                  kinds: Optional[set] = None, expected_head: Optional[str] = None) -> dict:
    """Verify chain integrity and (optionally) every recorded artefact.

    Returns a report with one entry per failed check, the index of the first
    inconsistent block and overall status.
    """
    base_dir = Path(base_dir)
    report = {"ledger": str(path), "n_blocks": 0, "chain_ok": True,
              "artefacts_ok": True, "failures": [], "first_bad_block": None,
              "artefacts_checked": 0}
    try:
        blocks = load_blocks(path)
    except (OSError, json.JSONDecodeError) as exc:
        report.update(chain_ok=False, failures=[{"check": "parse", "detail": str(exc)}])
        return report
    report["n_blocks"] = len(blocks)
    prev = GENESIS_PREV
    for i, b in enumerate(blocks):
        problems = []
        if b.get("index") != i:
            problems.append("index out of sequence")
        if b.get("prev_hash") != prev:
            problems.append("prev_hash does not match previous block")
        if block_hash(b) != b.get("block_hash"):
            problems.append("block_hash does not match block content")
        if b.get("params_sha256") != sha256_json(b.get("params", {})):
            problems.append("params_sha256 does not match params")
        if problems:
            report["chain_ok"] = False
            report["failures"].append({"check": "chain", "block": i, "step": b.get("step"),
                                       "detail": "; ".join(problems)})
            if report["first_bad_block"] is None:
                report["first_bad_block"] = i
        prev = b.get("block_hash")
        if check_files:
            for role in ("inputs", "outputs"):
                for a in b.get(role, []):
                    if kinds is not None and a.get("kind") not in kinds:
                        continue
                    p = Path(a["path"])
                    p = p if p.is_absolute() else base_dir / p
                    report["artefacts_checked"] += 1
                    if not p.exists():
                        ok, detail = False, "missing"
                    else:
                        digest = sha256_file(p)
                        ok = digest == a["sha256"]
                        detail = "digest mismatch" if not ok else ""
                    if not ok:
                        report["artefacts_ok"] = False
                        report["failures"].append({"check": "artefact", "block": i,
                                                   "step": b.get("step"), "role": role,
                                                   "path": a["path"], "detail": detail})
                        if report["first_bad_block"] is None:
                            report["first_bad_block"] = i
    report["head"] = blocks[-1]["block_hash"] if blocks else None
    report["anchor_ok"] = True
    if expected_head is not None:
        exp = expected_head.lower().removeprefix("0x")
        if report["head"] != exp:
            report["anchor_ok"] = False
            report["failures"].append({"check": "anchor", "block": len(blocks) - 1,
                                       "step": blocks[-1].get("step") if blocks else None,
                                       "detail": "ledger head differs from anchored head"})
    report["ok"] = report["chain_ok"] and report["artefacts_ok"] and report["anchor_ok"]
    return report


def verify_unit_proof(proof_doc: dict, ledger_path: Optional[str | Path] = None,
                      expected_head: Optional[str] = None) -> dict:
    """Verify a per-unit (regency or cell) inclusion proof.

    1. The record and its sibling path must reproduce the root (Eq. 3).
    2. If a ledger is supplied, its hash chain must be intact (no file access
       needed) and the root must be the Merkle root recorded by the block of the
       step named in the proof (``ledger_step``), not merely appear anywhere.
    3. If an externally anchored head is supplied, the ledger head must equal it,
       which binds the record to a time-stamped release.
    """
    ok_proof = verify_record_proof(proof_doc["record"], proof_doc["proof"], proof_doc["root"])
    out = {"proof_ok": ok_proof, "root": proof_doc["root"], "unit": proof_doc.get("unit"),
           "proof_hashes": len(proof_doc["proof"])}
    if ledger_path is not None:
        chain = verify_ledger(ledger_path, ".", check_files=False, expected_head=expected_head)
        out["chain_ok"] = chain["chain_ok"]
        out["ledger_head"] = chain.get("head")
        blocks = load_blocks(ledger_path)
        step = proof_doc.get("ledger_step")
        key = proof_doc.get("root_key")
        cands = [b for b in blocks if step is None or b.get("step") == step]
        roots = {v for b in cands for k, v in b.get("merkle_roots", {}).items() if key is None or k == key}
        out["root_in_ledger_block"] = proof_doc["root"] in roots
        if expected_head is not None:
            out["anchor_ok"] = chain["anchor_ok"]
    out["ok"] = (out["proof_ok"] and out.get("chain_ok", True) and out.get("root_in_ledger_block", True)
                 and out.get("anchor_ok", True))
    return out


def ledger_overhead(path: str | Path) -> dict:
    """Size statistics of a ledger file."""
    blocks = load_blocks(path)
    size = os.path.getsize(path)
    n_art = sum(len(b.get("inputs", [])) + len(b.get("outputs", [])) for b in blocks)
    return {"ledger_bytes": size, "n_blocks": len(blocks), "n_artefact_records": n_art}
