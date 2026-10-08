"""Controlled tampering experiment on a completed run.

A copy of the run directory (and of the input files referenced by the ledger)
is modified in one specific way per scenario, and ``verify_ledger`` is run on
the copy.  The table reports whether the change is detected and which block
and artefact the verifier points to (localisation).
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .hashing import canonical_json
from .ledger import block_hash, load_blocks, verify_ledger, verify_unit_proof


def _under(dst: Path, path: str | Path) -> Path:
    """Map a ledger path into the scratch copy (never onto the original)."""
    p = Path(path)
    return dst / (p.relative_to(p.anchor) if p.is_absolute() else p)


def _rewrite_paths(ledger_src: Path, dst_ledger: Path, dst: Path) -> None:
    """Copy the ledger; absolute artefact paths are re-rooted under ``dst``.

    Re-rooting changes block content, so absolute-path ledgers are re-hashed
    in the copy (relative-path ledgers, the normal case, are copied verbatim).
    """
    blocks = load_blocks(ledger_src)
    changed = False
    for b in blocks:
        for role in ("inputs", "outputs"):
            for a in b[role]:
                if Path(a["path"]).is_absolute():
                    a["path"] = _under(dst, a["path"]).relative_to(dst).as_posix()
                    changed = True
    if changed:
        prev = "0" * 64
        for b in blocks:
            b["prev_hash"] = prev
            b["block_hash"] = block_hash(b)
            prev = b["block_hash"]
        dst_ledger.write_text("\n".join(canonical_json(b) for b in blocks) + "\n", encoding="utf-8", newline="\n")
    else:
        shutil.copy2(ledger_src, dst_ledger)


def _copy_run(ledger_path: Path, base_dir: Path, dst: Path) -> Path:
    for b in load_blocks(ledger_path):
        for role in ("inputs", "outputs"):
            for a in b[role]:
                src = Path(a["path"])
                src = src if src.is_absolute() else base_dir / src
                tgt = _under(dst, a["path"])
                tgt.parent.mkdir(parents=True, exist_ok=True)
                if src.exists() and not tgt.exists():
                    shutil.copy2(src, tgt)
    lp = _under(dst, ledger_path.resolve())
    lp.parent.mkdir(parents=True, exist_ok=True)
    _rewrite_paths(ledger_path, lp, dst)
    return lp


def _edit_csv_value(path: Path, col_idx: int = -1, row: int = 1, delta: float = 1e-6):
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[row].split(",")
    try:
        cells[col_idx] = repr(float(cells[col_idx]) + delta)
    except ValueError:
        cells[col_idx] = cells[col_idx] + "x"
    lines[row] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _safe(d: Path, rel: str) -> Path:
    """Resolve ``rel`` inside the scratch directory ``d``; refuse anything else."""
    p = (d / rel).resolve()
    if not p.is_relative_to(d.resolve()) or p == d.resolve():
        raise RuntimeError(f"refusing to modify a file outside the scratch copy: {p}")
    return p


def _first(blocks: list, step: str, role: str, pred=lambda a: True) -> str:
    for b in blocks:
        if b["step"] == step:
            for a in b[role]:
                if pred(a):
                    return a["path"]
    raise KeyError(f"{step}/{role}")


SCENARIOS = [
    "Control (no change)",
    "Input grid value +1e-6",
    "Inventory coordinate edit",
    "Expert weight changed in config",
    "Susceptibility percentile edited",
    "Priority score edited in output",
    "Block deleted from ledger",
    "Block content rewritten and re-hashed",
    "Unit proof record altered",
    "Suffix rewritten and re-chained (no anchor)",
    "Suffix rewritten and re-chained (anchored head)",
]


def run_tamper_tests(run_dir: str | Path, base_dir: str | Path = ".") -> pd.DataFrame:
    run_dir, base_dir = Path(run_dir), Path(base_dir).resolve()
    ledger = run_dir / "ledger.jsonl"
    rows = []
    for name in SCENARIOS:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            lp = _copy_run(ledger, base_dir, d)
            bl = load_blocks(lp)        # copy: all paths relative to d
            if name == "Input grid value +1e-6":
                _edit_csv_value(_safe(d, _first(bl, "criteria", "inputs")))
            elif name == "Inventory coordinate edit":
                _edit_csv_value(_safe(d, _first(bl, "inventory", "inputs")), row=2)
            elif name == "Expert weight changed in config":
                f = _safe(d, _first(bl, "register_inputs", "inputs", lambda a: a["kind"] == "config"))
                txt = f.read_text(encoding="utf-8")
                f.write_text(txt.replace("slope: 0.27", "slope: 0.28", 1) if "slope: 0.27" in txt
                             else txt + "\n# edited\n", encoding="utf-8", newline="\n")
            elif name == "Susceptibility percentile edited":
                _edit_csv_value(_safe(d, _first(bl, "susceptibility", "outputs",
                                                lambda a: a["path"].endswith("susceptibility_maps.csv"))))
            elif name == "Priority score edited in output":
                _edit_csv_value(_safe(d, _first(bl, "priority", "outputs",
                                                lambda a: a["path"].endswith("priority_units.csv"))),
                                col_idx=-3)
            elif name == "Block deleted from ledger":
                lines = lp.read_text(encoding="utf-8").splitlines()
                del lines[3]
                lp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            elif name == "Block content rewritten and re-hashed":
                bl[4]["summary"]["injected"] = True
                bl[4]["block_hash"] = block_hash(bl[4])   # adversary re-hashes this block only
                lp.write_text("\n".join(canonical_json(b) for b in bl) + "\n", encoding="utf-8", newline="\n")
            elif name == "Unit proof record altered":
                pf = _safe(d, _first(bl, "priority", "outputs", lambda a: a["kind"] == "proof"))
                doc = json.loads(pf.read_text(encoding="utf-8"))
                doc["record"]["rank"] = int(doc["record"]["rank"]) + 1
                res = verify_unit_proof(doc, lp)
                rows.append({"scenario": name, "detected": not res["ok"],
                             "check": "Merkle inclusion proof", "first_bad_block": None,
                             "artefact": pf.name})
                continue
            expected = None
            if name.startswith("Suffix rewritten"):
                # adversary edits block 4 and recomputes every later hash consistently
                anchored_head = bl[-1]["block_hash"]
                bl[4]["summary"]["injected"] = True
                prev = bl[3]["block_hash"]
                for b in bl[4:]:
                    b["prev_hash"] = prev
                    b["block_hash"] = block_hash(b)
                    prev = b["block_hash"]
                lp.write_text("\n".join(canonical_json(b) for b in bl) + "\n", encoding="utf-8", newline="\n")
                if "anchored" in name:
                    expected = anchored_head
            rep = verify_ledger(lp, d, expected_head=expected)
            f0 = rep["failures"][0] if rep["failures"] else {}
            art = Path(f0["path"]).name if f0.get("path") else f0.get("detail", "")
            rows.append({"scenario": name, "detected": not rep["ok"],
                         "check": f0.get("check", "all" if rep["ok"] else ""),
                         "first_bad_block": rep["first_bad_block"],
                         "first_bad_step": f0.get("step", ""), "artefact": art})
    return pd.DataFrame(rows)
