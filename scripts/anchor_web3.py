"""Anchor a TRACE-LS ledger head on an EVM chain (optional; needs network).

Requirements: ``pip install web3>=6`` and a deployed ProvenanceAnchor contract
(contracts/ProvenanceAnchor.sol, e.g. on the Sepolia test network).

Environment variables
    RPC_URL            HTTPS endpoint of the chain
    ANCHOR_ADDRESS     deployed contract address
    PRIVATE_KEY        key of the submitting account (never commit it)

Usage
    python scripts/anchor_web3.py outputs/westjava/ledger_head.json "TRACE-LS West Java v1"

The transaction hash printed at the end should be reported in the paper's
data-availability statement; anyone can then run
    trace-ls verify --ledger ledger.jsonl --expected-head <head>
and compare <head> with the value in the on-chain Anchored event.
"""
import json
import os
import sys

ABI = [{
    "inputs": [{"internalType": "bytes32", "name": "digest", "type": "bytes32"},
               {"internalType": "string", "name": "label", "type": "string"}],
    "name": "anchor", "outputs": [], "stateMutability": "nonpayable", "type": "function",
}]


def main() -> int:
    from web3 import Web3  # imported lazily: optional dependency

    head_file, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "TRACE-LS"
    head = json.load(open(head_file))["ledger_head"]
    w3 = Web3(Web3.HTTPProvider(os.environ["RPC_URL"]))
    acct = w3.eth.account.from_key(os.environ["PRIVATE_KEY"])
    c = w3.eth.contract(address=Web3.to_checksum_address(os.environ["ANCHOR_ADDRESS"]), abi=ABI)
    tx = c.functions.anchor(bytes.fromhex(head), label).build_transaction({
        "from": acct.address, "nonce": w3.eth.get_transaction_count(acct.address)})
    signed = acct.sign_transaction(tx)
    raw = getattr(signed, "raw_transaction", None) or signed.rawTransaction
    txh = w3.eth.send_raw_transaction(raw)
    rec = w3.eth.wait_for_transaction_receipt(txh)
    print(json.dumps({"ledger_head": head, "tx_hash": txh.hex(), "block": rec.blockNumber,
                      "gas_used": rec.gasUsed}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
