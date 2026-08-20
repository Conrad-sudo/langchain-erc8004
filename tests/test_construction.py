"""
Construction: address resolution, the contract cache, and the version handshake.

These are the behaviours every later milestone sits on. In particular the
"unregistered chain still works if you supply addresses" path is what keeps the
package usable when ERC-8004 launches on a chain faster than this table
updates.
"""

import logging

import pytest
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from web3 import Web3
from web3.exceptions import BadFunctionCallOutput

from langchain_erc8004.client import (
    ERC8004Error,
    RegistryClient,
    RegistryNotConfigured,
    redact_url,
)
from langchain_erc8004.networks import (
    IDENTITY_MAINNET,
    IDENTITY_TESTNET,
    REPUTATION_MAINNET,
    REPUTATION_TESTNET,
)
from langchain_erc8004.plans import DEFAULT_GAS
from langchain_erc8004.toolkit import ERC8004Toolkit, _rpc_errors
from tests.web3_mocks import (
    BASE_SEPOLIA_CHAIN_ID,
    CUSTOM_IDENTITY,
    CUSTOM_REPUTATION,
    UNKNOWN_CHAIN_ID,
    VALIDATION_ADDRESS,
)

# ---- the published surface ----


def test_the_version_matches_the_installed_distribution():
    """Read from importlib.metadata, never duplicated in the source.

    A hardcoded __version__ that disagrees with what pip installed is worse
    than none at all: it is the string a consumer quotes in a bug report.
    """
    from importlib.metadata import version

    import langchain_erc8004

    assert langchain_erc8004.__version__ == version("langchain-erc8004")
    assert "__version__" in langchain_erc8004.__all__


# ---- the LangChain contract ----


def test_toolkit_is_a_langchain_toolkit(toolkit):
    # The package's whole surface is get_tools(); being a real BaseToolkit is
    # what lets an agent framework consume it without a shim.
    assert isinstance(toolkit, BaseToolkit)
    tools = toolkit.get_tools()
    assert tools and all(isinstance(t, BaseTool) for t in tools)


def test_tool_names_are_the_stable_contract(toolkit):
    """Tool names are what a model is prompted with, so they are an API.

    Treated as stable from 0.1.0: renaming one silently breaks every agent
    already prompted against it. New tools may be added; these may not move.
    """
    assert {t.name for t in toolkit.get_tools()} == {
        "get_registry_info",
        "get_agent",
        "agent_exists",
        "get_agent_owner",
        "get_agent_uri",
        "get_agent_wallet",
        "get_agent_metadata",
        "resolve_registration_file",
        "verify_agent_endpoint",
        "get_feedback_clients",
        "get_agent_feedback",
        "list_all_feedback",
        "get_feedback_summary",
        "read_feedback",
        "get_last_feedback_index",
        "get_response_count",
        "aggregate_feedback",
        "give_rating",
        "give_feedback",
        "revoke_feedback",
        "append_response",
        "register_agent",
        "parse_registration_receipt",
        "set_agent_uri",
        "set_agent_metadata",
        "transfer_agent",
        "build_agent_wallet_typed_data",
        "set_agent_wallet",
        "unset_agent_wallet",
    }


def test_every_tool_documents_itself(toolkit):
    # The docstring is the model's only guidance on when to call a tool; an
    # undocumented one is worse than an absent one.
    for t in toolkit.get_tools():
        assert t.description and len(t.description) > 80, t.name


# ---- defaults ----


def test_tx_mode_defaults_to_eoa(toolkit):
    assert toolkit.tx_mode == "eoa"


def test_tx_mode_calls_is_accepted(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="calls")
    assert toolkit.tx_mode == "calls"


def test_invalid_tx_mode_is_rejected(mock_web3):
    # pydantic's ValidationError is a ValueError, so callers can catch either.
    with pytest.raises(ValueError):
        ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="batched")  # type: ignore[arg-type]


def test_rpc_url_or_client_is_required():
    with pytest.raises(ValueError, match="rpc_url or a pre-built client"):
        ERC8004Toolkit()


def test_unreachable_rpc_raises_connection_error(mock_web3):
    mock_web3.w3.is_connected.return_value = False
    with pytest.raises(ConnectionError, match="Could not connect"):
        ERC8004Toolkit(rpc_url="http://dead-rpc")


# ---- address resolution ----


def test_known_mainnet_chain_resolves_the_mainnet_pair(toolkit):
    assert toolkit.client.identity_registry == IDENTITY_MAINNET
    assert toolkit.client.reputation_registry == REPUTATION_MAINNET
    assert toolkit.client.chain_name == "Base"


def test_known_testnet_chain_resolves_the_testnet_pair(mock_web3):
    mock_web3.set_chain_id(BASE_SEPOLIA_CHAIN_ID)
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc")
    assert toolkit.client.identity_registry == IDENTITY_TESTNET
    assert toolkit.client.reputation_registry == REPUTATION_TESTNET


def test_unregistered_chain_without_addresses_raises_with_advice(mock_web3):
    mock_web3.set_chain_id(UNKNOWN_CHAIN_ID)
    with pytest.raises(ERC8004Error) as excinfo:
        ERC8004Toolkit(rpc_url="http://fake-rpc")
    message = str(excinfo.value)
    assert "identity_registry and reputation_registry" in message
    # The error has to point at the fix: the addresses are almost certainly the
    # canonical ones, because ERC-8004 reuses them on every chain.
    assert "same address on every chain" in message


def test_unregistered_chain_with_supplied_addresses_succeeds(mock_web3):
    mock_web3.set_chain_id(UNKNOWN_CHAIN_ID)
    toolkit = ERC8004Toolkit(
        rpc_url="http://fake-rpc",
        identity_registry=CUSTOM_IDENTITY,
        reputation_registry=CUSTOM_REPUTATION,
    )
    # Checksummed on the way in, so downstream contract construction cannot
    # trip over a lowercase address.
    assert toolkit.client.identity_registry == Web3.to_checksum_address(CUSTOM_IDENTITY)
    assert toolkit.client.reputation_registry == Web3.to_checksum_address(CUSTOM_REPUTATION)


def test_supplied_addresses_override_a_known_chain(mock_web3):
    # An override always wins -- a fork, a local deployment, or a chain whose
    # table entry is wrong should never be overruled by the bundled pair.
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", identity_registry=CUSTOM_IDENTITY)
    assert toolkit.client.identity_registry.lower() == CUSTOM_IDENTITY.lower()
    assert toolkit.client.reputation_registry == REPUTATION_MAINNET


# ---- the Validation Registry is opt-in ----


def test_validation_registry_is_absent_by_default(toolkit):
    assert toolkit.client.validation_registry is None


def test_using_validation_without_an_address_explains_why(toolkit):
    with pytest.raises(RegistryNotConfigured) as excinfo:
        _ = toolkit.client.validation
    message = str(excinfo.value)
    # The failure must say this is a property of ERC-8004, not a missing
    # feature of the package -- otherwise the reader goes looking for the
    # address that does not exist.
    assert "no canonical deployment" in message
    assert "validation_registry=" in message


def test_validation_error_reaches_a_tool_as_a_tool_exception(toolkit):
    # Core errors are already written for a reader; _rpc_errors must not bury
    # them under a second "Could not ..." layer.
    with pytest.raises(ToolException, match="no canonical deployment"):
        with _rpc_errors("read validation status"):
            _ = toolkit.client.validation


def test_validation_registry_is_usable_when_supplied(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", validation_registry=VALIDATION_ADDRESS)
    assert toolkit.client.validation_registry == Web3.to_checksum_address(VALIDATION_ADDRESS)
    assert toolkit.client.validation is not None


# ---- the version handshake ----


def test_versions_are_read_once_at_construction(toolkit, mock_web3):
    assert toolkit.client.versions == {"identity": "2.0.0", "reputation": "2.0.0"}
    identity = mock_web3.identity()
    # One call at construction; the cached value serves every later read.
    assert identity.functions.getVersion.return_value.call.call_count == 1
    toolkit.registry_info()
    assert identity.functions.getVersion.return_value.call.call_count == 1


def test_version_check_can_be_skipped(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", check_version=False)
    assert toolkit.client.versions == {}
    assert mock_web3.identity().functions.getVersion.return_value.call.call_count == 0


def test_unexpected_major_version_warns_but_does_not_fail(mock_web3, caplog):
    mock_web3.set_version(mock_web3.identity(), "3.0.0")
    with caplog.at_level(logging.WARNING):
        toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc")
    # Construction succeeded: a hard failure here would break every consumer
    # the moment upstream ships a new major behind the proxy.
    assert toolkit.client.versions["identity"] == "3.0.0"
    assert any("3.0.0" in message for message in caplog.messages)
    assert any("UUPS" in message for message in caplog.messages)


def test_patch_bump_is_not_warned_about(mock_web3, caplog):
    mock_web3.set_version(mock_web3.identity(), "2.1.7")
    with caplog.at_level(logging.WARNING):
        toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc")
    assert toolkit.client.version_warnings == []
    assert caplog.messages == []


def test_unreadable_version_warns_but_does_not_fail(mock_web3, caplog):
    # A flaky endpoint and a mistyped address look identical here, so this
    # cannot be fatal -- the first real call reports which it was.
    mock_web3.break_version(mock_web3.identity(), BadFunctionCallOutput("no code"))
    with caplog.at_level(logging.WARNING):
        toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc")
    assert "identity" not in toolkit.client.versions
    assert any("Could not read getVersion()" in m for m in caplog.messages)


# ---- contract caching ----


def test_contracts_are_built_once_per_address(toolkit, mock_web3):
    first = toolkit.client.identity
    second = toolkit.client.identity
    assert first is second
    # Identity and reputation are distinct contracts at distinct addresses.
    assert toolkit.client.reputation is not first


# ---- registry_info ----


def test_registry_info_reports_the_pairing(toolkit, mock_web3):
    mock_web3.set_paired_identity(IDENTITY_MAINNET)
    info = toolkit.registry_info()
    assert info["chain_id"] == 8453
    assert info["chain_name"] == "Base"
    assert info["identity_registry"]["address"] == IDENTITY_MAINNET
    assert info["identity_registry"]["version"] == "2.0.0"
    assert info["registries_paired"] is True
    assert info["validation_registry"] is None
    assert info["warnings"] == []


def test_registry_info_flags_a_mismatched_pair(toolkit, mock_web3):
    """A reputation registry bound elsewhere returns real-looking nonsense.

    Feedback read from it describes agents in a different identity registry,
    so it must be surfaced rather than averaged into a trust decision.
    """
    mock_web3.set_paired_identity(CUSTOM_IDENTITY)
    info = toolkit.registry_info()
    assert info["registries_paired"] is False
    assert any("not the" in w for w in info["warnings"])


def test_registry_info_includes_validation_when_configured(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", validation_registry=VALIDATION_ADDRESS)
    mock_web3.set_paired_identity(IDENTITY_MAINNET)
    info = toolkit.registry_info()
    assert info["validation_registry"]["address"].lower() == VALIDATION_ADDRESS.lower()
    assert info["validation_registry"]["version"] == "2.0.0"


# ---- sharing a client ----


def test_a_prebuilt_client_can_be_reused(mock_web3):
    client = RegistryClient("http://fake-rpc")
    first = ERC8004Toolkit(client=client)
    second = ERC8004Toolkit(client=client, tx_mode="calls")
    assert first.client is second.client
    assert first.tx_mode == "eoa"
    assert second.tx_mode == "calls"


def test_chain_id_is_exposed_on_the_toolkit(toolkit):
    assert toolkit.chain_id == 8453


# ---- gas configuration (plans.py wiring) ----


def test_gas_config_defaults(toolkit):
    assert toolkit.gas_cfg.estimate_gas is True
    assert toolkit.gas_cfg.gas_buffer == 1.25
    assert toolkit.gas_cfg.default_gas == DEFAULT_GAS


def test_default_gas_overrides_merge_over_the_table(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", default_gas={"register": 1})
    assert toolkit.gas_cfg.default_gas["register"] == 1
    # Merged over, not replacing: the untouched keys survive.
    assert toolkit.gas_cfg.default_gas["give_feedback"] == DEFAULT_GAS["give_feedback"]


def test_gas_estimation_can_be_switched_off(mock_web3):
    toolkit = ERC8004Toolkit(rpc_url="http://fake-rpc", estimate_gas=False)
    assert toolkit.gas_cfg.estimate_gas is False


def test_gas_buffer_below_one_is_rejected(mock_web3):
    # Would shrink a successful estimate into a guaranteed out-of-gas.
    with pytest.raises(ValueError, match="gas_buffer must be >= 1.0"):
        ERC8004Toolkit(rpc_url="http://fake-rpc", gas_buffer=0.9)


def test_gas_tables_are_not_shared_between_toolkits(mock_web3):
    """A mutable default leaking across instances would be a silent footgun.

    One toolkit's override must not reach another's table, nor the module
    constant every other consumer reads.
    """
    first = ERC8004Toolkit(rpc_url="http://fake-rpc", default_gas={"register": 1})
    second = ERC8004Toolkit(rpc_url="http://fake-rpc")
    assert second.gas_cfg.default_gas["register"] == DEFAULT_GAS["register"]
    assert first.gas_cfg.default_gas is not second.gas_cfg.default_gas
    assert DEFAULT_GAS["register"] != 1


# ---- credentials must not travel in error text ----


def test_rpc_credentials_are_redacted_from_errors(mock_web3):
    """Provider URLs carry the API key in the path; error text travels.

    A ToolException reaches the model's context and the application's logs, so
    a raw endpoint in an error message leaks the key to both. Observed against
    a real Alchemy URL during multi-chain testing.
    """
    mock_web3.w3.is_connected.return_value = False
    # Shaped like an Alchemy key (32 chars of [A-Za-z0-9_-]) but unmistakably
    # not one. A test that proves credentials do not leak must not itself carry
    # a live credential into a public repository -- do not substitute a real
    # key here to make it "realistic".
    secret = "fake-alchemy-key-not-a-real-one0"
    url = f"https://base-mainnet.g.alchemy.com/v2/{secret}"
    with pytest.raises(ConnectionError) as excinfo:
        ERC8004Toolkit(rpc_url=url)
    message = str(excinfo.value)
    assert secret not in message
    # Still useful: the host is what tells you which endpoint died.
    assert "base-mainnet.g.alchemy.com" in message


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://host.example/v2/SECRET", "https://host.example/…"),
        ("https://host.example/?apikey=SECRET", "https://host.example?…"),
        ("https://host.example", "https://host.example"),
        ("https://host.example/", "https://host.example"),
    ],
)
def test_redact_url_keeps_the_host_and_drops_the_rest(url, expected):
    assert redact_url(url) == expected
