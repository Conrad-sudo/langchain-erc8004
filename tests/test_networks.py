"""
Integrity of the chain table.

No RPC here -- these check the table's internal consistency, which is what a
typo in a 48-entry hand-maintained dict actually breaks. Liveness is
scripts/verify_networks.py's job.
"""

from web3 import Web3

from langchain_erc8004.networks import (
    IDENTITY_MAINNET,
    IDENTITY_TESTNET,
    KNOWN_NETWORKS,
    REPUTATION_MAINNET,
    REPUTATION_TESTNET,
    addresses_for,
    chain_name,
)

# The four canonical addresses, as published upstream. Duplicated literally
# rather than imported into the assertion, so a bad edit to networks.py fails
# here instead of silently agreeing with itself.
EXPECTED_ADDRESSES = {
    "identity_mainnet": "0x8004A169FB4a3325136EB29fA0ceB6D2e539a432",
    "identity_testnet": "0x8004A818BFB912233c491871b3d84c89A494BD9e",
    "reputation_mainnet": "0x8004BAa17C55a88189AE136b182e5fdA19dE9b63",
    "reputation_testnet": "0x8004B663056A597Dffe9eCcC1965A193B7388713",
}


def test_canonical_addresses_are_exact():
    assert IDENTITY_MAINNET == EXPECTED_ADDRESSES["identity_mainnet"]
    assert IDENTITY_TESTNET == EXPECTED_ADDRESSES["identity_testnet"]
    assert REPUTATION_MAINNET == EXPECTED_ADDRESSES["reputation_mainnet"]
    assert REPUTATION_TESTNET == EXPECTED_ADDRESSES["reputation_testnet"]


def test_canonical_addresses_are_checksummed():
    # web3 rejects a mis-checksummed address at contract construction, which
    # would fail every call on every chain at once.
    for address in EXPECTED_ADDRESSES.values():
        assert Web3.to_checksum_address(address) == address


def test_table_covers_every_upstream_deployment():
    # 24 mainnet + 24 testnet deployments in the upstream README.
    assert len(KNOWN_NETWORKS) == 48
    mainnets = [c for c in KNOWN_NETWORKS.values() if c.mainnet]
    assert len(mainnets) == 24
    assert len(KNOWN_NETWORKS) - len(mainnets) == 24


def test_every_entry_is_complete():
    for chain_id, chain in KNOWN_NETWORKS.items():
        assert chain.name, f"chain {chain_id} has no name"
        assert chain.rpc_url, f"chain {chain_id} has no rpc_url"
        assert chain.rpc_url.startswith("https://"), (
            f"chain {chain_id} rpc_url is not https: {chain.rpc_url}"
        )


def test_chain_names_are_unique():
    names = [c.name for c in KNOWN_NETWORKS.values()]
    assert len(names) == len(set(names))


def test_addresses_follow_the_mainnet_flag():
    for chain_id, chain in KNOWN_NETWORKS.items():
        identity, reputation = addresses_for(chain_id)  # type: ignore[misc]
        if chain.mainnet:
            assert (identity, reputation) == (IDENTITY_MAINNET, REPUTATION_MAINNET)
        else:
            assert (identity, reputation) == (IDENTITY_TESTNET, REPUTATION_TESTNET)


def test_unregistered_chain_returns_none_rather_than_guessing():
    # Not an error: the caller supplies the pair. See client._resolve_pair.
    assert addresses_for(999_999_331) is None


def test_mainnet_flag_is_not_inferable_from_chain_id():
    """The reason the flag is stored explicitly rather than computed.

    Every heuristic anyone reaches for -- "big ids are testnets", "testnets
    come after their mainnet", "low ids are mainnets" -- is wrong somewhere in
    this table. These five entries are the counterexamples.
    """
    # Low id, testnet. Hedera's mainnet (295) has no deployment at all.
    assert KNOWN_NETWORKS[296].mainnet is False
    # Injective's testnet id (1439) is *lower* than its mainnet id (1776).
    assert KNOWN_NETWORKS[1439].mainnet is False
    assert KNOWN_NETWORKS[1776].mainnet is True
    # Five-digit ids on both sides of the flag.
    assert KNOWN_NETWORKS[16602].mainnet is False
    assert KNOWN_NETWORKS[45056].mainnet is True
    # The largest id in the table is a mainnet; the second largest is not.
    assert KNOWN_NETWORKS[1187947933].mainnet is True
    assert KNOWN_NETWORKS[324705682].mainnet is False


def test_chain_name_falls_back_for_unknown_chains():
    assert chain_name(8453) == "Base"
    assert chain_name(999_999_331) == "chain 999999331"
