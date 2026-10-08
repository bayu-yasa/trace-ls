"""Deterministic hashing utilities.

All provenance records in TRACE-LS are hashed with SHA-256 over the JSON
Canonicalization Scheme (RFC 8785), so that two semantically identical records
always produce the same digest on any platform and in any language.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20  # 1 MiB


def _normalise(obj: Any) -> Any:
    """Convert numpy / pandas scalars and containers into plain JSON types."""
    try:  # numpy is optional at import time for this module
        import numpy as np

        if isinstance(obj, np.generic):
            obj = obj.item()
        elif isinstance(obj, np.ndarray):
            obj = obj.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None  # JSON has no NaN; encode explicitly as null
        return obj
    if isinstance(obj, dict):
        return {str(k): _normalise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def _es_number(x: float) -> str:
    """ECMAScript Number::toString, as required by RFC 8785 (JCS)."""
    if x == 0:
        return "0"
    r = repr(x)                                  # shortest round-trip digits
    sign = "-" if r.startswith("-") else ""
    r = r.lstrip("-")
    if "e" in r:
        mant, exp = r.split("e")
        exp = int(exp)
    else:
        mant, exp = r, 0
    if "." in mant:
        ip, fp = mant.split(".")
    else:
        ip, fp = mant, ""
    digits = (ip + fp).lstrip("0")
    lead_zeros = len(ip + fp) - len((ip + fp).lstrip("0"))
    n = len(ip) - lead_zeros + exp               # decimal exponent: value = 0.digits * 10^n
    digits = digits.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        es = ("+" if e >= 0 else "-") + str(abs(e))
        out = digits[0] + ("." + digits[1:] if k > 1 else "") + "e" + es
    return sign + out


def _jcs(obj: Any) -> str:
    if obj is None:
        return "null"
    if obj is True:
        return "true"
    if obj is False:
        return "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError("NaN/Infinity cannot be serialised")
        return _es_number(obj)
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_jcs(v) for v in obj) + "]"
    if isinstance(obj, dict):
        items = sorted(obj.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _jcs(v) for k, v in items) + "}"
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Canonical JSON (RFC 8785 JSON Canonicalization Scheme) used for all hashing.

    Keys are sorted by UTF-16 code units, numbers follow the ECMAScript
    serialisation and the result is encoded as UTF-8, so the same digests can be
    recomputed in any language with a JCS library (or ``JSON.stringify`` with
    sorted keys in a web browser).
    """
    return _jcs(_normalise(obj))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


class HashTimer:
    """Accumulates wall-clock time spent on provenance hashing (overhead)."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.bytes = 0
        self.files = 0

    def as_dict(self) -> dict:
        return {"hash_seconds": self.seconds, "hashed_bytes": self.bytes,
                "hashed_files": self.files}


def sha256_file(path: str | Path, timer: HashTimer | None = None) -> str:
    """Stream a file through SHA-256 (constant memory)."""
    t0 = time.perf_counter()
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            n += len(chunk)
            h.update(chunk)
    if timer is not None:
        timer.seconds += time.perf_counter() - t0
        timer.bytes += n
        timer.files += 1
    return h.hexdigest()
