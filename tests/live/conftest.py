"""
Opt-in fixtures for tests that touch real chains.

Everything here is skipped unless the environment asks for it, because these
tests are slow, depend on public endpoints, and -- for the write suite -- spend
testnet ether and leave permanent records on a public chain.

    ERC8004_LIVE=1 pytest -m live                     # reads only
    ERC8004_LIVE=1 ERC8004_LIVE_WRITES=1 pytest -m live   # also broadcasts

Two gates rather than one, deliberately. Reads are safe to run anywhere;
broadcasting is not something a `pytest -m live` in someone's CI should start
doing because a single variable was set. The write gate additionally requires a
funded key and refuses to run on any chain that is not a testnet.

RPC endpoints come from ERC8004_LIVE_BASE_RPC / ERC8004_LIVE_SEPOLIA_RPC, or
fall back to the BASE_RPC_URL / SEPOLIA_RPC_URL a developer already has in
their .env. No endpoint is bundled: the public ones in networks.py are for
trying the library out, not for a test suite hammering them.
"""

import os
from pathlib import Path

import pytest

from langchain_erc8004.toolkit import ERC8004Toolkit

BASE_CHAIN_ID = 8453
SEPOLIA_CHAIN_ID = 11155111

# Chains the write suite will broadcast to. Mainnet is not on this list and
# must never be: these tests register agents and leave feedback.
TESTNET_CHAIN_IDS = {SEPOLIA_CHAIN_ID, 84532}


def _endpoint(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def pytest_collection_modifyitems(config, items):
    """Mark everything in *this directory* `live`, so nothing runs by accident.

    The path filter is load-bearing. pytest hands this hook the whole collected
    session, not just the items under the conftest that defines it, so marking
    unconditionally marks the entire suite live -- and with
    `addopts = "-m 'not live'"` that silently deselects all 534 mocked tests
    and reports success. Caught exactly that way.
    """
    here = Path(__file__).parent.resolve()
    for item in items:
        if here in Path(str(item.path)).resolve().parents:
            item.add_marker(pytest.mark.live)


@pytest.fixture(scope="session")
def live_enabled():
    if not os.environ.get("ERC8004_LIVE"):
        pytest.skip("set ERC8004_LIVE=1 to run tests against real endpoints")


@pytest.fixture(scope="session")
def base(live_enabled):
    """A toolkit on Base mainnet, where the real agent population lives."""
    url = _endpoint("ERC8004_LIVE_BASE_RPC", "BASE_RPC_URL")
    if not url:
        pytest.skip("set ERC8004_LIVE_BASE_RPC (or BASE_RPC_URL) for Base tests")
    toolkit = ERC8004Toolkit(rpc_url=url)
    assert toolkit.chain_id == BASE_CHAIN_ID, f"expected Base, got {toolkit.chain_id}"
    return toolkit


@pytest.fixture(scope="session")
def sepolia(live_enabled):
    """A toolkit on Ethereum Sepolia, used for everything that writes."""
    url = _endpoint("ERC8004_LIVE_SEPOLIA_RPC", "SEPOLIA_RPC_URL")
    if not url:
        pytest.skip("set ERC8004_LIVE_SEPOLIA_RPC (or SEPOLIA_RPC_URL) for Sepolia tests")
    toolkit = ERC8004Toolkit(rpc_url=url)
    assert toolkit.chain_id == SEPOLIA_CHAIN_ID, f"expected Sepolia, got {toolkit.chain_id}"
    return toolkit


@pytest.fixture(scope="session")
def signer(live_enabled):
    """The account the write suite broadcasts from.

    Skips unless writes are explicitly enabled *and* a key is present. The key
    is read from the environment and never logged -- only the address it
    derives is ever printed or asserted on.
    """
    if not os.environ.get("ERC8004_LIVE_WRITES"):
        pytest.skip("set ERC8004_LIVE_WRITES=1 to broadcast transactions")
    key = os.environ.get("SEPOLIA_PRIVATE_KEY")
    if not key:
        pytest.skip("set SEPOLIA_PRIVATE_KEY to broadcast transactions")

    from eth_account import Account

    return Account.from_key(key if key.startswith("0x") else "0x" + key)


@pytest.fixture(scope="session")
def writer(sepolia, signer):
    """A toolkit bound to the signing account, plus a `send` helper.

    Returns `(toolkit, tools, send)`. `send` signs one plan's transaction and
    waits for it, asserting it did not revert -- a reverted transaction that a
    test merely logged would be a silent pass.
    """
    from langchain_erc8004.toolkit import ERC8004Toolkit as Kit

    toolkit = Kit(rpc_url=sepolia.client.w3.provider.endpoint_uri, from_address=signer.address)
    w3 = toolkit.client.w3
    if w3.eth.chain_id not in TESTNET_CHAIN_IDS:
        pytest.fail(f"refusing to broadcast on chain {w3.eth.chain_id}; testnets only")
    if w3.eth.get_balance(signer.address) == 0:
        pytest.skip(f"{signer.address} has no balance on chain {w3.eth.chain_id}")

    def send(plan):
        # Signed exactly as returned. This used to need a pop() first, which
        # was the bug: every consumer had to know to remove a key eth_account
        # would otherwise reject, and nothing consumer-facing said so.
        signed = signer.sign_transaction(plan["transactions"][0])
        tx_hash = w3.eth.send_raw_transaction(signed.raw_transaction)
        receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=180)
        assert receipt["status"] == 1, f"transaction reverted: {tx_hash.hex()}"
        return receipt

    return toolkit, {t.name: t for t in toolkit.get_tools()}, send
