// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title ProvenanceAnchor
/// @notice Minimal anchoring contract for TRACE-LS ledgers.  It stores nothing
///         but emits an event that binds a 32-byte ledger head (or Merkle root)
///         to a block timestamp and the submitting address.  Only the digest is
///         published: no data, coordinates or personal information go on-chain.
contract ProvenanceAnchor {
    event Anchored(bytes32 indexed digest, string label, address indexed submitter, uint256 timestamp);

    mapping(bytes32 => uint256) public firstSeen;   // digest => block timestamp

    function anchor(bytes32 digest, string calldata label) external {
        if (firstSeen[digest] == 0) {
            firstSeen[digest] = block.timestamp;
        }
        emit Anchored(digest, label, msg.sender, block.timestamp);
    }
}
