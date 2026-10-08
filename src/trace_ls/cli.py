"""Command-line interface: ``python -m trace_ls <command>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print(obj):
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="trace-ls", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the full workflow")
    r.add_argument("--config", required=True)
    r.add_argument("--out", default=None)
    r.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    r.add_argument("--no-figures", action="store_true")

    v = sub.add_parser("verify", help="verify ledger chain and artefact digests")
    v.add_argument("--ledger", required=True)
    v.add_argument("--base", default=".", help="directory that ledger paths are relative to")
    v.add_argument("--chain-only", action="store_true")
    v.add_argument("--report", default=None, help="write the verification report (JSON) to this file")
    v.add_argument("--expected-head", default=None,
                   help="head hash anchored externally (e.g. on-chain); must match")
    v.add_argument("--reexecute", metavar="CONFIG", default=None,
                   help="re-run the workflow from CONFIG into a temporary directory and compare "
                        "data-output digests with the ledger")

    pv = sub.add_parser("verify-proof", help="verify one regency or cell inclusion proof")
    pv.add_argument("proof")
    pv.add_argument("--ledger", default=None,
                    help="ledger of the run: checks the hash chain and the root of the named block")
    pv.add_argument("--expected-head", default=None,
                    help="externally time-stamped / anchored ledger head; must equal the ledger head")

    pc = sub.add_parser("prove-cell", help="issue the inclusion proof of one grid cell")
    pc.add_argument("--run", required=True, help="run directory (with ledger.jsonl)")
    pc.add_argument("--cell", required=True, help="cell id, e.g. c0001234")
    pc.add_argument("--out", default=None)

    xp = sub.add_parser("export-prov", help="export a ledger as W3C PROV-JSON")
    xp.add_argument("--ledger", required=True)
    xp.add_argument("--out", required=True)

    tq = sub.add_parser("timestamp-query", help="RFC 3161 time-stamp request for the ledger head")
    tq.add_argument("--ledger", required=True)
    tq.add_argument("--out", required=True, help="request file (.tsq)")

    tv = sub.add_parser("timestamp-verify", help="verify an RFC 3161 time-stamp of the ledger head")
    tv.add_argument("--ledger", required=True)
    tv.add_argument("--tsr", required=True)
    tv.add_argument("--ca", required=True, help="TSA root certificate (PEM)")
    tv.add_argument("--untrusted", default=None, help="TSA signing certificate (PEM)")

    sm = sub.add_parser("simulate", help="known-truth experiment on the grid and catalogue of a run")
    sm.add_argument("--run", required=True, help="run directory (criteria_matrix.csv, events.csv)")
    sm.add_argument("--config", required=True, help="configuration of that run (criteria, weights)")
    sm.add_argument("--out", default=None)
    sm.add_argument("--reps", type=int, default=200)
    sm.add_argument("--gamma", type=float, default=None, help="reporting exponent (default: estimated)")

    t = sub.add_parser("tamper-test", help="controlled tampering experiment on a run")
    t.add_argument("--run", required=True)
    t.add_argument("--base", default=".")
    t.add_argument("--out", default=None)

    b = sub.add_parser("benchmark", help="data-independent computational benchmarks")
    b.add_argument("--out", default="outputs/benchmark")
    b.add_argument("--quick", action="store_true")

    d = sub.add_parser("demo", help="generate SYNTHETIC data and run the workflow on it")
    d.add_argument("--dir", default="demo")

    a = sub.add_parser("anchor-payload", help="print the 32-byte value to anchor on-chain")
    a.add_argument("--ledger", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .pipeline import run
        res = run(args.config, args.out, force=args.force, make_figures=not args.no_figures)
        _print({"out_dir": res["out_dir"], "ledger_head": res["ledger_head"],
                "hash_overhead_fraction": res["summary"]["hash_overhead_fraction"]})
        return 0

    if args.cmd == "verify":
        from .ledger import load_blocks, verify_ledger
        rep = verify_ledger(args.ledger, args.base, check_files=not args.chain_only,
                            expected_head=args.expected_head)
        if args.reexecute:
            import tempfile
            from .pipeline import run
            with tempfile.TemporaryDirectory() as tmp:
                res = run(args.reexecute, Path(tmp) / "rerun", make_figures=False)
                new = {}
                for blk in load_blocks(Path(res["out_dir"]) / "ledger.jsonl"):
                    for o in blk["outputs"]:
                        if o["kind"] == "data":
                            new[Path(o["path"]).name] = o["sha256"]
            old = {}
            for blk in load_blocks(args.ledger):
                for o in blk["outputs"]:
                    if o["kind"] == "data":
                        old[Path(o["path"]).name] = o["sha256"]
            skip = {"run_summary.json"}  # contains wall-clock timings
            diff = sorted(k for k in old if k not in skip and new.get(k) != old[k])
            rep["reexecution"] = {"compared": len([k for k in old if k not in skip]),
                                  "mismatched": diff, "ok": not diff}
            rep["ok"] = rep["ok"] and not diff
        if args.report:
            Path(args.report).write_text(json.dumps(rep, indent=2, sort_keys=True, default=str), encoding="utf-8", newline="\n")
        _print(rep)
        return 0 if rep["ok"] else 1

    if args.cmd == "verify-proof":
        from .ledger import verify_unit_proof
        doc = json.loads(Path(args.proof).read_text(encoding="utf-8"))
        res = verify_unit_proof(doc, args.ledger, expected_head=args.expected_head)
        _print(res)
        return 0 if res["ok"] else 1

    if args.cmd == "prove-cell":
        from .provenance import prove_cell
        out = args.out or str(Path(args.run) / "proofs" / f"cell_{args.cell}.json")
        doc = prove_cell(args.run, args.cell, out)
        _print({"cell": args.cell, "proof_file": out, "proof_hashes": len(doc["proof"]), "root": doc["root"]})
        return 0

    if args.cmd == "export-prov":
        from .provenance import check_prov_json, export_prov
        doc = export_prov(args.ledger)
        errs = check_prov_json(doc)
        Path(args.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        _print({"out": args.out, "entities": len(doc["entity"]), "activities": len(doc["activity"]),
                "agents": len(doc["agent"]), "integrity_errors": errs})
        return 0 if not errs else 1

    if args.cmd in ("timestamp-query", "timestamp-verify"):
        from .ledger import load_blocks
        from .provenance import timestamp_query, timestamp_verify
        head = load_blocks(args.ledger)[-1]["block_hash"]
        if args.cmd == "timestamp-query":
            timestamp_query(head, args.out)
            _print({"ledger_head": head, "request": args.out})
            return 0
        res = timestamp_verify(head, args.tsr, args.ca, args.untrusted)
        res["ledger_head"] = head
        _print(res)
        return 0 if res["ok"] else 1

    if args.cmd == "simulate":
        from .pipeline import load_config
        from .simulation import run_experiment
        from .weights import expert_weights
        cfg = load_config(args.config)
        ids = [c["id"] for c in cfg["criteria"]]
        dirs = [c.get("direction", "benefit") for c in cfg["criteria"]]
        w = expert_weights(ids, cfg["weights"]["expert"])
        res = run_experiment(args.run, args.out or Path(args.run) / "simulation", n_rep=args.reps,
                             seed=int(cfg.get("simulation", {}).get("seed", int(cfg["seed"]) + 1)),
                             cell_size=float(cfg["grid"]["cell_size_m"]), gamma=args.gamma,
                             criteria=ids, directions=dirs, expert_w=w)
        print(res["fidelity"][res["fidelity"]["model_a"] == "all maps"].to_string(index=False))
        _print(res["meta"])
        return 0

    if args.cmd == "tamper-test":
        from .tamper import run_tamper_tests
        df = run_tamper_tests(args.run, args.base)
        out = Path(args.out or Path(args.run) / "tamper_tests.csv")
        df.to_csv(out, index=False, lineterminator="\n")
        print(df.to_string(index=False))
        return 0

    if args.cmd == "benchmark":
        from .benchmark import bench_hashing, bench_merkle, bench_promethee, machine_info
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if args.quick:
            p = bench_promethee(sizes_fast=(10**3, 10**4), sizes_naive=(300, 600))
            mk = bench_merkle(sizes=(100, 1000))
            hs = bench_hashing(sizes_mb=(1,))
        else:
            p, mk, hs = bench_promethee(), bench_merkle(), bench_hashing()
        p.to_csv(out / "bench_promethee.csv", index=False, lineterminator="\n")
        mk.to_csv(out / "bench_merkle.csv", index=False, lineterminator="\n")
        hs.to_csv(out / "bench_hashing.csv", index=False, lineterminator="\n")
        (out / "machine.json").write_text(json.dumps(machine_info(), indent=2), encoding="utf-8", newline="\n")
        from .figures import fig_benchmark
        fig_benchmark(out)
        print(p.to_string(index=False))
        print(mk.to_string(index=False))
        print(hs.to_string(index=False))
        return 0

    if args.cmd == "demo":
        from .synthetic import make_synthetic
        from .pipeline import run
        import os
        root = Path(args.dir)
        root.mkdir(parents=True, exist_ok=True)
        os.chdir(root)            # ledger paths are stored relative to the demo root
        make_synthetic("data")
        cfg = Path(__file__).resolve().parent / "demo_config.yaml"
        txt = cfg.read_text(encoding="utf-8").replace("{DATA}", "data").replace("{OUT}", "outputs")
        Path("demo_config.yaml").write_text(txt, encoding="utf-8", newline="\n")
        res = run("demo_config.yaml", force=True)
        _print({"out_dir": res["out_dir"], "ledger_head": res["ledger_head"]})
        return 0

    if args.cmd == "anchor-payload":
        from .ledger import load_blocks
        blocks = load_blocks(args.ledger)
        print("0x" + blocks[-1]["block_hash"])
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
