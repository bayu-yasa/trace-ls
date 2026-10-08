// TRACE-LS stand-alone verifier core (no dependencies; browser or Node >= 18).
// Recomputes a regency/cell Merkle proof, the ledger hash chain and the head,
// exactly as the Python package does: SHA-256 over RFC 8785 canonical JSON,
// Merkle leaves H(0x00 || leaf), internal nodes H(0x01 || left || right).
"use strict";

function canonical(v) {
  // RFC 8785 (JCS): sorted keys (UTF-16 code units), ECMAScript number format.
  if (v === null || typeof v !== "object") return JSON.stringify(v);
  if (Array.isArray(v)) return "[" + v.map(canonical).join(",") + "]";
  const keys = Object.keys(v).sort();
  return "{" + keys.map((k) => JSON.stringify(k) + ":" + canonical(v[k])).join(",") + "}";
}

const enc = new TextEncoder();
const subtle = (typeof crypto !== "undefined" && crypto.subtle) ? crypto.subtle : null;

async function sha256(bytes) {
  return new Uint8Array(await subtle.digest("SHA-256", bytes));
}
const hex = (b) => Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("");
const unhex = (h) => new Uint8Array(h.match(/../g).map((x) => parseInt(x, 16)));
function concat(...parts) {
  const n = parts.reduce((a, p) => a + p.length, 0);
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function merkleRoot(record, proof) {
  let h = await sha256(concat(new Uint8Array([0]), enc.encode(canonical(record))));
  for (const [side, sib] of proof) {
    const s = unhex(sib);
    if (side === "L") h = await sha256(concat(new Uint8Array([1]), s, h));
    else if (side === "R") h = await sha256(concat(new Uint8Array([1]), h, s));
    else throw new Error("invalid proof side " + side);
  }
  return hex(h);
}

async function verifyChain(ledgerText) {
  const blocks = ledgerText.split(/\r?\n/).filter((l) => l.trim()).map((l) => JSON.parse(l));
  let prev = "0".repeat(64);
  const problems = [];
  for (let i = 0; i < blocks.length; i++) {
    const b = blocks[i];
    const body = Object.assign({}, b);
    delete body.block_hash;
    const h = hex(await sha256(enc.encode(canonical(body))));
    if (b.index !== i) problems.push(`block ${i}: index out of sequence`);
    if (b.prev_hash !== prev) problems.push(`block ${i}: prev_hash does not match previous block`);
    if (h !== b.block_hash) problems.push(`block ${i}: block_hash does not match block content`);
    const ph = hex(await sha256(enc.encode(canonical(b.params || {}))));
    if (ph !== b.params_sha256) problems.push(`block ${i}: params_sha256 does not match params`);
    prev = b.block_hash;
  }
  return { blocks, head: blocks.length ? blocks[blocks.length - 1].block_hash : null, problems };
}

async function verifyAll(proofDoc, ledgerText, expectedHead) {
  const res = { unit: proofDoc.unit, proof_hashes: proofDoc.proof.length };
  const root = await merkleRoot(proofDoc.record, proofDoc.proof);
  res.proof_ok = root === proofDoc.root;
  if (ledgerText) {
    const ch = await verifyChain(ledgerText);
    res.chain_ok = ch.problems.length === 0;
    res.chain_problems = ch.problems;
    res.ledger_head = ch.head;
    const roots = ch.blocks
      .filter((b) => !proofDoc.ledger_step || b.step === proofDoc.ledger_step)
      .flatMap((b) => Object.entries(b.merkle_roots || {})
        .filter(([k]) => !proofDoc.root_key || k === proofDoc.root_key).map(([, v]) => v));
    res.root_in_ledger_block = roots.includes(proofDoc.root);
    if (expectedHead) res.anchor_ok = ch.head === expectedHead.toLowerCase().replace(/^0x/, "");
  }
  res.ok = res.proof_ok && res.chain_ok !== false && res.root_in_ledger_block !== false && res.anchor_ok !== false;
  return res;
}

if (typeof module !== "undefined") module.exports = { canonical, merkleRoot, verifyChain, verifyAll };
