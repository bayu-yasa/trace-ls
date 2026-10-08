"""Data-independent computational benchmarks.

1. Exactness and run time of the O(q n log n) PROMETHEE II net flow versus
   the naive O(q n^2) computation.
2. Merkle tree construction, proof size and proof verification time versus
   the number of committed records.
3. SHA-256 file hashing throughput (provenance overhead per byte).
"""
from __future__ import annotations

import os
import platform
import tempfile
import time

import numpy as np
import pandas as pd

from .mcdm import unicriterion_net_flow, unicriterion_net_flow_chunked, unicriterion_net_flow_naive
from .merkle import MerkleTree, record_to_leaf, verify_proof
from .hashing import sha256_file


def _best_of(fn, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def bench_promethee(sizes_fast=(10**3, 10**4, 10**5, 10**6), sizes_naive=(500, 1000, 2000, 4000, 8000),
                    sizes_chunked=(500, 1000, 2000, 4000, 8000, 16000, 32000),
                    m: int = 6, seed: int = 1) -> pd.DataFrame:
    """Exact sort/prefix-sum flows versus two pairwise baselines.

    naive: dense n x n preference matrix (NumPy, O(n^2) memory);
    chunked: pairwise in row blocks (NumPy, O(n * 2048) memory), the fair baseline.
    All timings are the best of three runs (one run for chunked n >= 16000).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sorted(set(sizes_fast) | set(sizes_naive) | set(sizes_chunked)):
        X = rng.normal(size=(n, m))
        q = 0.05 * (np.percentile(X, 99, axis=0) - np.percentile(X, 1, axis=0))
        p = 10 * q
        fast = lambda: [unicriterion_net_flow(X[:, j], q[j], p[j]) for j in range(m)]
        row = {"n": n, "m": m, "fast_seconds": _best_of(fast)}
        a = np.column_stack(fast())
        if n in sizes_naive:
            naive = lambda: [unicriterion_net_flow_naive(X[:, j], q[j], p[j]) for j in range(m)]
            row["naive_seconds"] = _best_of(naive, repeat=3)
            row["max_abs_diff"] = float(np.max(np.abs(a - np.column_stack(naive()))))
        if n in sizes_chunked:
            chunked = lambda: [unicriterion_net_flow_chunked(X[:, j], q[j], p[j]) for j in range(m)]
            row["chunked_seconds"] = _best_of(chunked, repeat=3 if n < 16000 else 1)
            row["max_abs_diff_chunked"] = float(np.max(np.abs(a - np.column_stack(chunked()))))
        rows.append(row)
    return pd.DataFrame(rows)


def bench_merkle(sizes=(10**2, 10**3, 10**4, 10**5, 10**6), seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        vals = rng.random(n)
        recs = [{"cell_id": f"c{i:07d}", "pct": round(float(v), 6)} for i, v in enumerate(vals)]
        t0 = time.perf_counter()
        tree = MerkleTree.from_records(recs)
        t_build = time.perf_counter() - t0
        idx = rng.integers(0, n, 200)
        t0 = time.perf_counter()
        proofs = [tree.proof(int(i)) for i in idx]
        t_proof = (time.perf_counter() - t0) / len(idx)
        leaves = [record_to_leaf(recs[int(i)]) for i in idx]
        t0 = time.perf_counter()
        ok = all(verify_proof(l, pr, tree.root) for l, pr in zip(leaves, proofs))
        t_ver = (time.perf_counter() - t0) / len(idx)
        rows.append({"n_records": n, "build_seconds": t_build, "proof_seconds": t_proof,
                     "verify_seconds": t_ver, "proof_hashes_max": max(len(p) for p in proofs),
                     "proof_bytes_max": max(len(p) for p in proofs) * 33, "all_verified": ok})
    return pd.DataFrame(rows)


def bench_hashing(sizes_mb=(1, 10, 100)) -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for mb in sizes_mb:
            f = os.path.join(d, f"blob_{mb}.bin")
            with open(f, "wb") as fh:
                fh.write(os.urandom(mb * (1 << 20)))
            t = _best_of(lambda: sha256_file(f))
            rows.append({"size_mb": mb, "seconds": t, "mb_per_s": mb / t})
    return pd.DataFrame(rows)


def machine_info() -> dict:
    info = {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "numpy": np.__version__}
    try:  # Linux: CPU model and memory, for the hardware statement of the paper
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                info["memory_gb"] = round(int(line.split()[1]) / 1024**2, 1)
                break
    except OSError:
        pass
    return info
