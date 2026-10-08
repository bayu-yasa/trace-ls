"""Binary Merkle tree with domain separation and inclusion proofs.

Leaf hash     : H(0x00 || leaf_bytes)
Internal hash : H(0x01 || left || right)

Domain separation (as in RFC 6962) prevents a leaf from being re-interpreted
as an internal node.  An odd node at the end of a level is promoted unchanged
to the next level (no duplication), which avoids the duplicate-leaf ambiguity
of Bitcoin-style trees.

A Merkle root lets a third party verify that the record for one spatial unit
(a grid cell or a regency) belongs to a published result set by checking a
proof of ceil(log2(n)) hashes, without access to the other records.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

from .hashing import canonical_json

_LEAF = b"\x00"
_NODE = b"\x01"


def leaf_hash(leaf: bytes) -> bytes:
    return hashlib.sha256(_LEAF + leaf).digest()


def node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE + left + right).digest()


def record_to_leaf(record: dict) -> bytes:
    """Canonical byte encoding of one record (dict) for use as a leaf."""
    return canonical_json(record).encode("utf-8")


@dataclass
class MerkleTree:
    levels: List[List[bytes]] = field(default_factory=list)

    @classmethod
    def from_leaves(cls, leaves: Iterable[bytes]) -> "MerkleTree":
        level = [leaf_hash(x) for x in leaves]
        if not level:
            raise ValueError("Merkle tree needs at least one leaf")
        levels = [level]
        while len(level) > 1:
            nxt = []
            for i in range(0, len(level) - 1, 2):
                nxt.append(node_hash(level[i], level[i + 1]))
            if len(level) % 2 == 1:
                nxt.append(level[-1])  # promote odd node
            level = nxt
            levels.append(level)
        return cls(levels)

    @classmethod
    def from_records(cls, records: Sequence[dict]) -> "MerkleTree":
        return cls.from_leaves(record_to_leaf(r) for r in records)

    @property
    def root(self) -> str:
        return self.levels[-1][0].hex()

    @property
    def n_leaves(self) -> int:
        return len(self.levels[0])

    def proof(self, index: int) -> list:
        """Inclusion proof: list of [side, sibling_hex] from leaf to root.

        side = "L" means the sibling is on the left of the running hash.
        Promoted (unpaired) nodes contribute no proof element.
        """
        if not 0 <= index < self.n_leaves:
            raise IndexError(index)
        path = []
        idx = index
        for level in self.levels[:-1]:
            if idx % 2 == 1:
                path.append(["L", level[idx - 1].hex()])
            elif idx + 1 < len(level):
                path.append(["R", level[idx + 1].hex()])
            # else: promoted node, nothing to add
            idx //= 2
        return path


def verify_proof(leaf: bytes, proof: list, root_hex: str) -> bool:
    """Recompute the root from a leaf and its proof and compare."""
    h = leaf_hash(leaf)
    for side, sib_hex in proof:
        sib = bytes.fromhex(sib_hex)
        if side == "L":
            h = node_hash(sib, h)
        elif side == "R":
            h = node_hash(h, sib)
        else:
            raise ValueError(f"invalid proof side {side!r}")
    return h.hex() == root_hex


def verify_record_proof(record: dict, proof: list, root_hex: str) -> bool:
    return verify_proof(record_to_leaf(record), proof, root_hex)
