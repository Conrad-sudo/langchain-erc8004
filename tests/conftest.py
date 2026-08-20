"""
Shared fixtures for mocking web3 so tests never make real network calls.

Strategy: replace the `Web3` name inside langchain_erc8004.client with a
MagicMock, but keep the real `Web3.to_checksum_address` static method so
address validation and formatting behave exactly as in production. client.py is
the only module that constructs a Web3 or a Contract, so patching it there
covers the toolkit too -- networks.py is pure data and needs no patching.
"""

from unittest.mock import MagicMock

import pytest
from web3 import Web3 as RealWeb3

import langchain_erc8004.client as client_module
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import BASE_CHAIN_ID, Web3Env


@pytest.fixture
def mock_web3(monkeypatch):
    mock_w3_cls = MagicMock(name="Web3")
    mock_w3_cls.to_checksum_address.side_effect = RealWeb3.to_checksum_address
    mock_w3_cls.HTTPProvider.return_value = "fake-provider"

    w3_instance = MagicMock(name="w3")
    w3_instance.is_connected.return_value = True
    # A real chain id, so address resolution goes through the same
    # KNOWN_NETWORKS lookup it would on Base rather than matching a MagicMock.
    w3_instance.eth.chain_id = BASE_CHAIN_ID
    mock_w3_cls.return_value = w3_instance

    env = Web3Env(mock_w3_cls, w3_instance)
    w3_instance.eth.contract.side_effect = env._contract_side_effect

    monkeypatch.setattr(client_module, "Web3", mock_w3_cls)
    return env


@pytest.fixture
def toolkit(mock_web3):
    """An ERC8004Toolkit bound to Base mainnet, with no Validation Registry."""
    return ERC8004Toolkit(rpc_url="http://fake-rpc")


@pytest.fixture
def tools(toolkit):
    """The toolkit's tools by name, invoked as an agent would via .invoke()."""
    return {t.name: t for t in toolkit.get_tools()}
