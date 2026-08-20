"""
Test-only address constants and the Web3Env mock-contract registry, kept out of
conftest.py so test modules can import them without colliding with the
conftest module name.
"""

from unittest.mock import MagicMock

from eth_typing import ABI
from eth_utils.abi import function_signature_to_4byte_selector
from web3 import Web3 as RealWeb3
from web3.exceptions import ContractCustomError, ContractLogicError

from langchain_erc8004.abis import (
    IDENTITY_REGISTRY_ABI,
    REPUTATION_REGISTRY_ABI,
    VALIDATION_REGISTRY_ABI,
)
from langchain_erc8004.networks import (
    IDENTITY_MAINNET,
    IDENTITY_TESTNET,
    REPUTATION_MAINNET,
    REPUTATION_TESTNET,
)
from langchain_erc8004.typed_data import ERC1271_ABI, ERC1271_MAGIC_VALUE

# Base mainnet: a registered chain with a real agent population, so the default
# fixture exercises the mainnet address pair.
BASE_CHAIN_ID = 8453
BASE_SEPOLIA_CHAIN_ID = 84532
# Not in KNOWN_NETWORKS and not plausibly ever added -- the unregistered-chain
# path must be reachable without the test breaking when a real chain is listed.
UNKNOWN_CHAIN_ID = 999_999_331

VALIDATION_ADDRESS = "0x" + "77" * 20
# Hex letters, so lowercase and checksummed forms actually differ.
CUSTOM_IDENTITY = "0x" + "ab" * 20
CUSTOM_REPUTATION = "0x" + "cd" * 20

AGENT_OWNER = "0x" + "11" * 20
CLIENT_A = "0x" + "22" * 20

CURRENT_VERSION = "2.0.0"

# EIP712("ERC8004IdentityRegistry", "1") from the registry's initializer, in the
# 7-tuple shape ERC-5267's eip712Domain() returns:
# (fields, name, version, chainId, verifyingContract, salt, extensions).
EIP712_DOMAIN_NAME = "ERC8004IdentityRegistry"
EIP712_DOMAIN_VERSION = "1"


def EIP712_DOMAIN(chain_id: int, address: str) -> tuple:
    return (
        b"\x0f",
        EIP712_DOMAIN_NAME,
        EIP712_DOMAIN_VERSION,
        chain_id,
        address,
        b"\x00" * 32,
        [],
    )


def _arg_type(arg: dict) -> str:
    """An ABI input's canonical type, expanding struct components.

    `register(string, MetadataEntry[])` has an input of type "tuple[]", but its
    selector is computed over "(string,bytes)[]". Reading `arg["type"]` alone
    would produce a selector no node dispatches on.
    """
    if not arg["type"].startswith("tuple"):
        return arg["type"]
    inner = ",".join(_arg_type(c) for c in arg.get("components", []))
    return arg["type"].replace("tuple", f"({inner})", 1)


def selector(abi: ABI, fn_name: str, arg_types: str | None = None) -> str:
    """The real 4-byte selector for a function in an ABI.

    Computed from the ABI rather than hardcoded, so a test asserting a selector
    checks the calldata a node would actually dispatch on, not a constant
    copied from the same place the code reads it. `arg_types` disambiguates
    overloads such as the three `register` variants.
    """
    entries = [
        e
        for e in abi
        if e.get("type") == "function" and e.get("name") == fn_name  # type: ignore[union-attr]
    ]
    if not entries:
        raise AssertionError(f"{fn_name} is not in this ABI")
    for entry in entries:
        types = ",".join(_arg_type(i) for i in entry["inputs"])  # type: ignore[typeddict-item]
        if arg_types is None or types == arg_types:
            return "0x" + function_signature_to_4byte_selector(f"{fn_name}({types})").hex()
    raise AssertionError(f"No {fn_name} overload with args ({arg_types})")


class Web3Env:
    """Handle returned by the mock_web3 fixture, for configuring contracts.

    One distinct mock per (address, ABI) pair, mirroring the client's own
    contract cache, so a test can configure a contract either before or after
    the client is constructed.
    """

    def __init__(self, mock_w3_cls, w3_instance):
        self.mock_w3_cls = mock_w3_cls
        self.w3 = w3_instance
        self._contracts: dict[tuple[str, int], MagicMock] = {}

    def _contract_side_effect(self, address, abi):
        key = (address, id(abi))
        if key not in self._contracts:
            mock = MagicMock(name=f"contract[{address}]")
            # Real Contract objects always expose .address, and call-building
            # code reads it directly rather than going through .functions.
            mock.address = address
            # Real Contract objects expose .abi, and code that builds a second
            # contract from an existing one's ABI reads it directly.
            mock.abi = abi
            # Real ABI encoding behind the mock. make_call goes through
            # encode_abi, and a MagicMock would hand back a MagicMock -- which
            # is neither a hex string nor JSON-serialisable, so plan-shape
            # assertions would pass on something no node could execute. An
            # offline Contract encodes for real without touching the network.
            offline = RealWeb3().eth.contract(address=address, abi=abi)
            mock.encode_abi.side_effect = offline.encode_abi
            # Likewise for log decoding: parse_registration_receipt reads a
            # real Registered event out of a receipt, and a MagicMock event
            # would let a broken decoder pass.
            mock.events = offline.events
            self._contracts[key] = mock
            # A registry that has not been configured still answers
            # getVersion(), so construction's version handshake does not have
            # to be set up by every single test.
            mock.functions.getVersion.return_value.call.return_value = CURRENT_VERSION
            # Likewise eip712Domain(): typed_data.read_domain reads it rather
            # than trusting a constant, so without a default every EIP-712 test
            # would have to stub it, and a MagicMock would reach keccak().
            # Lazy, so set_chain_id() before or after construction both work.
            mock.functions.eip712Domain.return_value.call.side_effect = lambda: EIP712_DOMAIN(
                self.w3.eth.chain_id, address
            )
            # And isValidSignature(): an address nobody configured is not a
            # wallet that answers "no", it is one that cannot be asked. Left as
            # a bare MagicMock it would return something bytes() happily turns
            # into b"" -- an answer, and the wrong one, from a contract that
            # does not implement the function at all.
            mock.functions.isValidSignature.return_value.call.side_effect = ContractLogicError(
                "execution reverted"
            )
        return self._contracts[key]

    def contract_for(self, address: str, abi: ABI) -> MagicMock:
        return self._contract_side_effect(RealWeb3.to_checksum_address(address), abi)

    def identity(self, address: str = IDENTITY_MAINNET) -> MagicMock:
        return self.contract_for(address, IDENTITY_REGISTRY_ABI)

    def reputation(self, address: str = REPUTATION_MAINNET) -> MagicMock:
        return self.contract_for(address, REPUTATION_REGISTRY_ABI)

    def validation(self, address: str = VALIDATION_ADDRESS) -> MagicMock:
        return self.contract_for(address, VALIDATION_REGISTRY_ABI)

    def set_chain_id(self, chain_id: int) -> None:
        self.w3.eth.chain_id = chain_id

    def enable_eoa(self, *, gas: int = 40_000, base_fee: int = 100) -> None:
        """Give the node the fields EOA rendering reads.

        Only needed for tx_mode="eoa": nonce, fee snapshot and gas estimate.
        Left unset by default so a test that expects "calls" mode to issue no
        RPC calls fails loudly rather than quietly reading a MagicMock.
        """
        self.w3.eth.get_transaction_count.return_value = 7
        self.w3.eth.get_block.return_value = {"baseFeePerGas": base_fee}
        self.w3.eth.max_priority_fee = 2
        self.w3.eth.gas_price = 50
        self.w3.eth.estimate_gas.return_value = gas

    def set_erc1271(self, address: str, accepts: bool | None) -> None:
        """What a wallet contract answers when asked isValidSignature.

        True/False are real answers; None restores "cannot be asked", which is
        every address's default and the only genuinely undecidable case.
        """
        call = self.contract_for(address, ERC1271_ABI).functions.isValidSignature
        call = call.return_value.call
        if accepts is None:
            call.side_effect = ContractLogicError("execution reverted")
            return
        call.side_effect = None
        call.return_value = ERC1271_MAGIC_VALUE if accepts else bytes(4)

    def set_version(self, contract: MagicMock, version: str) -> None:
        contract.functions.getVersion.return_value.call.return_value = version

    def break_version(self, contract: MagicMock, error: Exception) -> None:
        """Make getVersion() fail, as it does against a non-registry address."""
        contract.functions.getVersion.return_value.call.side_effect = error

    def set_paired_identity(
        self, address: str, reputation_address: str = REPUTATION_MAINNET
    ) -> None:
        """What the reputation registry reports as its identity registry."""
        reputation = self.reputation(reputation_address)
        reputation.functions.getIdentityRegistry.return_value.call.return_value = address

    def testnet_pair(self) -> tuple[MagicMock, MagicMock]:
        return self.identity(IDENTITY_TESTNET), self.reputation(REPUTATION_TESTNET)


def nonexistent_token_error(agent_id: int) -> ContractCustomError:
    """What web3 v7 actually raises for an unregistered agentId.

    Verified against Base mainnet 2026-08-17: the payload arrives *undecoded*
    even with the error in the ABI, so this reproduces the real shape rather
    than a friendlier stand-in the package would never see.
    """
    payload = "0x7e273289" + f"{agent_id:064x}"
    return ContractCustomError(payload, data=payload)


class IdentityEnv:
    """Configures identity-registry reads for one agent."""

    def __init__(self, env: Web3Env, address: str = IDENTITY_MAINNET):
        self.contract = env.identity(address)

    def _fn(self, name: str):
        return getattr(self.contract.functions, name).return_value.call

    def set_owner(self, owner: str) -> None:
        self._fn("ownerOf").return_value = owner

    def set_uri(self, uri: str) -> None:
        self._fn("tokenURI").return_value = uri

    def set_wallet(self, wallet: str) -> None:
        self._fn("getAgentWallet").return_value = wallet

    def set_metadata(self, value: bytes) -> None:
        self._fn("getMetadata").return_value = value

    def set_authorized(self, authorized: bool) -> None:
        """What isAuthorizedOrOwner reports -- the self-feedback guard (§8.3)."""
        self._fn("isAuthorizedOrOwner").return_value = authorized

    def set_missing(self, agent_id: int, *functions: str) -> None:
        """Make the named reads revert as they do for an unregistered agent."""
        for name in functions or (
            "ownerOf",
            "tokenURI",
            "getAgentWallet",
            "getMetadata",
            "isAuthorizedOrOwner",
        ):
            self._fn(name).side_effect = nonexistent_token_error(agent_id)


# --- reputation ---

# A second reviewer, so sybil-filtering tests have two distinct addresses to
# separate. CLIENT_A is defined above.
CLIENT_B = "0x" + "33" * 20
CLIENT_C = "0x" + "44" * 20
RESPONDER = "0x" + "55" * 20


class _Bound:
    """A stand-in for web3's bound function call, so `.call()` sees the args.

    MagicMock returns the same `return_value` no matter what a function is
    called with, which is fine for `ownerOf` and useless for `readAllFeedback`:
    every chunking test turns on the call producing *different* results for
    different client lists. This closes over the arguments instead.
    """

    def __init__(self, fn, args):
        self._fn = fn
        self._args = args

    def call(self, *args, **kwargs):
        return self._fn(*self._args)


def reverts(message: str) -> ContractLogicError:
    """A require(string) revert, as web3 surfaces it after decoding Error(string)."""
    return ContractLogicError(f"execution reverted: {message}")


class FeedbackStore:
    """An in-memory transliteration of the Reputation Registry's storage.

    Deliberately written as a direct port of the Solidity rather than in terms
    of anything in langchain_erc8004: the summary arithmetic is one of the
    things under test, so a fake that called the package's own implementation
    would assert nothing. The loops below mirror
    ReputationRegistryUpgradeable's, including the parts that are easy to get
    wrong -- 1-based indexes, revoked entries always excluded from getSummary,
    the empty-list-means-everyone fallback, and the mode tie-break.
    """

    def __init__(self):
        # agent_id -> client -> [entry, ...], index i is entry i+1
        self._feedback: dict[int, dict[str, list[dict]]] = {}
        self._responses: dict[tuple[int, str, int, str], int] = {}

    # -- writes, for arranging a test --

    def give(
        self,
        agent_id: int,
        client: str,
        value: int,
        value_decimals: int = 0,
        tag1: str = "",
        tag2: str = "",
        revoked: bool = False,
    ) -> int:
        client = RealWeb3.to_checksum_address(client)
        entries = self._feedback.setdefault(agent_id, {}).setdefault(client, [])
        entries.append(
            {
                "value": value,
                "value_decimals": value_decimals,
                "tag1": tag1,
                "tag2": tag2,
                "is_revoked": revoked,
            }
        )
        return len(entries)

    def respond(self, agent_id: int, client: str, index: int, responder: str) -> None:
        key = (agent_id, RealWeb3.to_checksum_address(client), index, responder)
        self._responses[key] = self._responses.get(key, 0) + 1

    # -- the contract's views --

    def get_clients(self, agent_id: int) -> list[str]:
        return list(self._feedback.get(agent_id, {}))

    def get_last_index(self, agent_id: int, client: str) -> int:
        client = RealWeb3.to_checksum_address(client)
        return len(self._feedback.get(agent_id, {}).get(client, []))

    def read_feedback(self, agent_id: int, client: str, index: int):
        if index <= 0:
            raise reverts("index must be > 0")
        if index > self.get_last_index(agent_id, client):
            raise reverts("index out of bounds")
        client = RealWeb3.to_checksum_address(client)
        entry = self._feedback[agent_id][client][index - 1]
        return (
            entry["value"],
            entry["value_decimals"],
            entry["tag1"],
            entry["tag2"],
            entry["is_revoked"],
        )

    def _matching(self, agent_id, clients, tag1, tag2, include_revoked):
        # clientAddresses.length > 0 ? clientAddresses : $._clients[agentId]
        client_list = (
            [RealWeb3.to_checksum_address(c) for c in clients]
            if clients
            else self.get_clients(agent_id)
        )
        rows = []
        for client in client_list:
            entries = self._feedback.get(agent_id, {}).get(client, [])
            for offset, entry in enumerate(entries):
                if not include_revoked and entry["is_revoked"]:
                    continue
                if tag1 and entry["tag1"] != tag1:
                    continue
                if tag2 and entry["tag2"] != tag2:
                    continue
                rows.append((client, offset + 1, entry))
        return rows

    def read_all_feedback(self, agent_id, clients, tag1, tag2, include_revoked):
        rows = self._matching(agent_id, clients, tag1, tag2, include_revoked)
        return (
            [client for client, _, _ in rows],
            [index for _, index, _ in rows],
            [entry["value"] for _, _, entry in rows],
            [entry["value_decimals"] for _, _, entry in rows],
            [entry["tag1"] for _, _, entry in rows],
            [entry["tag2"] for _, _, entry in rows],
            [entry["is_revoked"] for _, _, entry in rows],
        )

    def get_summary(self, agent_id, clients, tag1, tag2):
        if not clients:
            raise reverts("clientAddresses required")
        rows = self._matching(agent_id, clients, tag1, tag2, include_revoked=False)

        total = 0
        # uint64[19] memory decimalCounts -- kept as the fixed array the
        # contract uses, so the mode tie-break resolves the same way.
        counts = [0] * 19
        for _, _, entry in rows:
            decimals = entry["value_decimals"]
            total += entry["value"] * 10 ** (18 - decimals)
            counts[decimals] += 1
        count = len(rows)
        if count == 0:
            return (0, 0, 0)

        mode, most = 0, 0
        for decimals in range(19):
            if counts[decimals] > most:  # strictly greater: ties keep the lower
                most, mode = counts[decimals], decimals

        average_wad = int(total / count) if total < 0 else total // count
        scale = 10 ** (18 - mode)
        summary = int(average_wad / scale) if average_wad < 0 else average_wad // scale
        return (count, summary, mode)

    def get_response_count(self, agent_id, client, index, responders):
        zero = "0x" + "00" * 20
        total = 0
        for (aid, stored_client, stored_index, responder), n in self._responses.items():
            if aid != agent_id:
                continue
            if client.lower() != zero and stored_client.lower() != client.lower():
                continue
            # A zero clientAddress makes the contract ignore feedbackIndex.
            if client.lower() != zero and index != 0 and stored_index != index:
                continue
            if responders and responder.lower() not in {r.lower() for r in responders}:
                continue
            total += n
        return total


class ReputationEnv:
    """Wires a FeedbackStore behind the reputation contract's mock functions."""

    def __init__(self, env: Web3Env, address: str = REPUTATION_MAINNET):
        self.contract = env.reputation(address)
        self.store = FeedbackStore()
        self.calls: list[tuple] = []

        for name, impl in (
            ("getClients", self.store.get_clients),
            ("getLastIndex", self.store.get_last_index),
            ("readFeedback", self.store.read_feedback),
            ("readAllFeedback", self.store.read_all_feedback),
            ("getSummary", self.store.get_summary),
            ("getResponseCount", self.store.get_response_count),
        ):
            self._bind(name, impl)

    def _bind(self, name, impl):
        def dispatch(*args, _name=name, _impl=impl):
            self.calls.append((_name, args))
            return _Bound(_impl, args)

        getattr(self.contract.functions, name).side_effect = dispatch

    def call_args(self, name: str) -> list[tuple]:
        """Every argument tuple `name` was called with, in order."""
        return [args for called, args in self.calls if called == name]
