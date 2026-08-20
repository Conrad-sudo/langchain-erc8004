"""
Identity writes: minting, repointing, metadata, and giving an agent away.

The load-bearing cases here are the ones where the registry's behaviour is not
what a reader would assume:

  * `register()` returns an agentId that a plan cannot see (§11.1), so the
    summary says `agent_id: null` and the id comes out of the receipt instead.
    Guessing it from a counter is wrong the moment somebody else registers in
    the same block.
  * Registration silently writes `agentWallet = msg.sender` (§11.2), which a
    caller who does not know will follow with a redundant wallet call.
  * `agentWallet` is a reserved metadata key (§11.3) and both write paths
    reject it.
  * A transfer **clears** the agentWallet: the registry overrides `_update` to
    blank it on any non-mint transfer, so the new owner inherits an agent with
    no operational wallet. An earlier version of this package documented the
    opposite; broadcasting on Sepolia settled it.
  * Registering and transferring are ERC-721 `_safeMint`/`safeTransferFrom`, so
    a recipient with code must answer `onERC721Received` or the whole thing
    reverts -- which is easy to walk into with a smart account.
"""

import json

import pytest
from eth_abi.abi import encode as abi_encode
from langchain_core.tools import ToolException
from web3 import Web3

from langchain_erc8004.abis import IDENTITY_REGISTRY_ABI
from langchain_erc8004.client import AgentNotFound
from langchain_erc8004.plans import DEFAULT_GAS, ROLE_ACTION
from langchain_erc8004.registries import identity
from langchain_erc8004.registries.identity import IdentityWriteError, NotAuthorized
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import (
    AGENT_OWNER,
    CLIENT_A,
    CLIENT_B,
    IdentityEnv,
    selector,
)

AGENT = 412
OWNER = Web3.to_checksum_address(AGENT_OWNER)
OTHER = Web3.to_checksum_address(CLIENT_A)
URI = "ipfs://bafkreiabc"


@pytest.fixture
def ident(mock_web3):
    """The identity registry, with the sender authorised and owning AGENT."""
    env = IdentityEnv(mock_web3)
    env.set_authorized(True)
    env.set_owner(OWNER)
    return env


@pytest.fixture
def writer(mock_web3, ident):
    return ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="calls", from_address=OWNER)


@pytest.fixture
def wtools(writer):
    return {t.name: t for t in writer.get_tools()}


def only_call(plan):
    assert len(plan["calls"]) == 1
    return plan["calls"][0]


def registered_log(client, agent_id, uri, owner, index=0):
    """A `Registered` log in the exact shape a node returns one.

    Built by hand rather than mocked: parse_registration_receipt decodes this
    with a real web3 event decoder, so anything wrong with the topic layout or
    the indexed/non-indexed split fails here rather than in production.
    `agentId` and `owner` are indexed (topics 1 and 2); `agentURI` is not, so
    it lives ABI-encoded in `data`.
    """
    return {
        "address": client.identity_registry,
        "topics": [
            Web3.keccak(text="Registered(uint256,string,address)"),
            agent_id.to_bytes(32, "big"),
            bytes.fromhex(owner[2:].rjust(64, "0")),
        ],
        "data": abi_encode(["string"], [uri]),
        "blockNumber": 1,
        "blockHash": b"\x11" * 32,
        "transactionHash": b"\x22" * 32,
        "transactionIndex": 0,
        "logIndex": index,
    }


# ---- registration (§11.1, §11.2) ----


class TestRegisterAgent:
    def test_the_bare_overload_is_used_with_no_uri(self, ident, writer):
        call = only_call(identity.register_agent(writer.client, from_address=OWNER))
        assert call["data"] == selector(IDENTITY_REGISTRY_ABI, "register", "")
        assert call["gas_key"] == "register"
        assert call["role"] == ROLE_ACTION

    def test_a_uri_selects_the_one_argument_overload(self, ident, writer):
        call = only_call(
            identity.register_agent(writer.client, from_address=OWNER, agent_uri=URI)
        )
        assert call["data"].startswith(selector(IDENTITY_REGISTRY_ABI, "register", "string"))

    def test_metadata_selects_the_two_argument_overload(self, ident, writer):
        call = only_call(
            identity.register_agent(
                writer.client,
                from_address=OWNER,
                agent_uri=URI,
                metadata={"name": "helper"},
            )
        )
        assert call["data"].startswith(
            selector(IDENTITY_REGISTRY_ABI, "register", "string,(string,bytes)[]")
        )

    def test_the_agent_id_is_not_guessed(self, ident, writer):
        # §11.1: the id comes from $._lastId++ during execution. Predicting it
        # is wrong as soon as anyone else registers in the same block.
        plan = identity.register_agent(writer.client, from_address=OWNER, agent_uri=URI)
        assert plan["summary"]["agent_id"] is None
        assert any("parse_registration_receipt" in w for w in plan["summary"]["warnings"])

    def test_the_silent_agent_wallet_is_announced(self, ident, writer):
        # §11.2: all three overloads write agentWallet = msg.sender. A caller
        # who does not know this emits a redundant set_agent_wallet next.
        plan = identity.register_agent(writer.client, from_address=OWNER)
        assert any("agentWallet" in w and OWNER in w for w in plan["summary"]["warnings"])

    def test_a_contract_sender_is_warned_it_may_not_be_able_to_hold_an_agent(
        self, ident, writer, mock_web3
    ):
        """register() is _safeMint to msg.sender, so the sender is the recipient.

        Observed on a fork: a plan built cleanly in calls mode for an ERC-7579
        account, and the registration reverted on-chain because the account
        answers no selector for onERC721Received. Nothing about
        `register()` -- four bytes, no arguments -- hints at that.
        """
        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        plan = identity.register_agent(writer.client, from_address=OWNER)
        warnings = " ".join(plan["summary"]["warnings"])
        assert "onERC721Received" in warnings
        assert OWNER in warnings

    def test_an_eoa_sender_is_not_warned(self, ident, writer, mock_web3):
        mock_web3.w3.eth.get_code.return_value = b""
        plan = identity.register_agent(writer.client, from_address=OWNER)
        assert not any("onERC721Received" in w for w in plan["summary"]["warnings"])

    def test_registering_without_a_uri_says_what_is_lost(self, ident, writer):
        plan = identity.register_agent(writer.client, from_address=OWNER)
        assert any("publishes no registration file" in w for w in plan["summary"]["warnings"])

    def test_the_reserved_key_is_refused_at_registration(self, ident, writer):
        # §11.3: the contract reverts with "reserved key"; this is that, one
        # round trip earlier and with the alternative named.
        with pytest.raises(IdentityWriteError, match="set_agent_wallet"):
            identity.register_agent(
                writer.client, from_address=OWNER, metadata={"agentWallet": OTHER}
            )

    def test_the_owner_is_the_sender(self, ident, writer):
        plan = identity.register_agent(writer.client, from_address=OTHER)
        assert plan["summary"]["owner"] == OTHER

    def test_registration_needs_no_agent_to_exist(self, ident, writer):
        # Nothing to preflight: there is no id yet, so no ownerOf call.
        identity.register_agent(writer.client, from_address=OWNER)
        writer.client.identity.functions.isAuthorizedOrOwner.assert_not_called()


class TestParseRegistrationReceipt:
    def test_it_reads_the_new_id_from_a_receipt(self, ident, writer):
        receipt = {"logs": [registered_log(writer.client, 777, URI, OTHER)]}
        result = identity.parse_registration_receipt(writer.client, receipt)
        assert result["agent_id"] == 777
        assert result["agent_uri"] == URI
        assert result["owner"] == OTHER
        assert result["agent_ref"].endswith(":777")

    def test_a_json_round_tripped_receipt_still_parses(self, ident, writer):
        # How a receipt actually reaches a tool: through a model, a queue, or
        # an HTTP boundary, with topics and data as hex strings.
        log = registered_log(writer.client, 5, URI, OTHER)
        as_json = json.loads(
            json.dumps(
                {
                    "logs": [
                        {
                            key: ("0x" + value.hex() if isinstance(value, bytes) else value)
                            for key, value in log.items()
                            if key != "topics"
                        }
                        | {"topics": ["0x" + t.hex() for t in log["topics"]]}
                    ]
                }
            )
        )
        assert identity.parse_registration_receipt(writer.client, as_json)["agent_id"] == 5

    def test_logs_from_other_contracts_are_ignored(self, ident, writer):
        """A log with our topic0 from someone else's contract must not decode.

        web3's process_receipt matches the event signature and ignores which
        contract emitted the log, so without an address filter this returns
        agent 9 -- an id the caller does not own. The receipts most likely to
        reach this function are batched ERC-4337 UserOps touching several
        protocols at once, which is precisely where a hostile contract could
        slip a matching log in.
        """
        noise = {**registered_log(writer.client, 9, URI, OTHER), "address": OTHER}
        receipt = {"logs": [noise, registered_log(writer.client, 12, URI, OTHER)]}
        assert identity.parse_registration_receipt(writer.client, receipt)["agent_id"] == 12

    def test_several_registrations_are_all_returned(self, ident, writer):
        receipt = {
            "logs": [
                registered_log(writer.client, 1, "", OTHER),
                registered_log(writer.client, 2, URI, OTHER, index=1),
            ]
        }
        result = identity.parse_registration_receipt(writer.client, receipt)
        assert result["count"] == 2
        assert [r["agent_id"] for r in result["registrations"]] == [1, 2]
        assert result["agent_id"] == 1
        assert result["warnings"]

    def test_an_empty_uri_reads_as_none_not_as_blank(self, ident, writer):
        receipt = {"logs": [registered_log(writer.client, 3, "", OTHER)]}
        assert identity.parse_registration_receipt(writer.client, receipt)["agent_uri"] is None

    def test_a_receipt_with_no_registration_says_what_to_check(self, ident, writer):
        with pytest.raises(IdentityWriteError) as err:
            identity.parse_registration_receipt(writer.client, {"logs": []})
        assert "reverted" in str(err.value)
        assert str(writer.client.chain_id) in str(err.value)

    def test_something_that_is_not_a_receipt_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError):
            identity.parse_registration_receipt(writer.client, "0xdeadbeef")


# ---- authorisation, shared by the three agent-keyed writes ----


class TestAuthorization:
    @pytest.mark.parametrize(
        ("call", "args"),
        [
            (identity.set_agent_uri, (URI,)),
            (identity.set_agent_metadata, ("name", "helper")),
            (identity.transfer_agent, (CLIENT_B,)),
        ],
    )
    def test_an_unauthorised_sender_is_refused(self, ident, writer, call, args):
        ident.set_authorized(False)
        with pytest.raises(NotAuthorized, match="get_agent_owner"):
            call(writer.client, AGENT, *args, from_address=OTHER)

    @pytest.mark.parametrize(
        ("call", "args"),
        [
            (identity.set_agent_uri, (URI,)),
            (identity.set_agent_metadata, ("name", "helper")),
            (identity.transfer_agent, (CLIENT_B,)),
        ],
    )
    def test_a_missing_agent_is_reported_as_missing(self, ident, writer, call, args):
        # isAuthorizedOrOwner reverts with ERC721NonexistentToken, so one call
        # covers both -- but "no such agent" and "not yours" need different fixes.
        ident.set_missing(AGENT, "isAuthorizedOrOwner")
        with pytest.raises(AgentNotFound):
            call(writer.client, AGENT, *args, from_address=OWNER)

    def test_nothing_is_encoded_when_authorisation_fails(self, ident, writer):
        ident.set_authorized(False)
        with pytest.raises(NotAuthorized):
            identity.set_agent_uri(writer.client, AGENT, URI, from_address=OTHER)
        writer.client.identity.encode_abi.assert_not_called()


# ---- setAgentURI ----


class TestSetAgentUri:
    def test_it_encodes_the_update(self, ident, writer):
        plan = identity.set_agent_uri(writer.client, AGENT, URI, from_address=OWNER)
        call = only_call(plan)
        assert call["data"].startswith(selector(IDENTITY_REGISTRY_ABI, "setAgentURI"))
        assert call["gas_key"] == "set_agent_uri"
        assert plan["summary"]["new_uri"] == URI
        assert plan["summary"]["uri_scheme"] == "ipfs"

    def test_an_empty_uri_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="cannot be empty"):
            identity.set_agent_uri(writer.client, AGENT, "  ", from_address=OWNER)

    def test_something_that_is_not_a_uri_is_flagged(self, ident, writer):
        # Live agents really do store raw JSON in tokenURI -- Arbitrum agent
        # 100 does -- so this is a mistake worth catching on the way in.
        plan = identity.set_agent_uri(
            writer.client, AGENT, '{"name":"helper"}', from_address=OWNER
        )
        assert plan["summary"]["uri_scheme"] is None
        assert any("no URI scheme" in w for w in plan["summary"]["warnings"])

    def test_the_verification_requirement_is_stated(self, ident, writer):
        # A new URI whose file does not claim this agent back leaves it
        # unverified to every reader -- §7.4, and easy to get wrong.
        plan = identity.set_agent_uri(writer.client, AGENT, URI, from_address=OWNER)
        assert any("registrations entry" in w for w in plan["summary"]["warnings"])


# ---- setMetadata (§11.3) ----


class TestSetAgentMetadata:
    def test_text_is_stored_as_utf8(self, ident, writer):
        plan = identity.set_agent_metadata(
            writer.client, AGENT, "name", "helper", from_address=OWNER
        )
        assert plan["summary"]["value_hex"] == "0x" + b"helper".hex()
        assert plan["summary"]["value_utf8"] == "helper"
        assert only_call(plan)["gas_key"] == "set_metadata"

    def test_hex_is_stored_as_bytes_when_asked(self, ident, writer):
        plan = identity.set_agent_metadata(
            writer.client, AGENT, "k", "0xdeadbeef", encoding="hex", from_address=OWNER
        )
        assert plan["summary"]["value_hex"] == "0xdeadbeef"
        assert plan["summary"]["value_bytes"] == 4

    def test_the_same_string_is_text_by_default(self, ident, writer):
        # The reason encoding is stated rather than sniffed: "0xdeadbeef" is a
        # perfectly good ten-character name, and guessing would store four
        # bytes instead.
        plan = identity.set_agent_metadata(
            writer.client, AGENT, "k", "0xdeadbeef", from_address=OWNER
        )
        assert plan["summary"]["value_bytes"] == 10

    def test_bad_hex_says_how_to_store_it_as_text(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="encoding='utf-8'"):
            identity.set_agent_metadata(
                writer.client, AGENT, "k", "zzz", encoding="hex", from_address=OWNER
            )

    def test_an_unknown_encoding_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="utf-8"):
            identity.set_agent_metadata(
                writer.client, AGENT, "k", "v", encoding="base64", from_address=OWNER
            )

    def test_the_reserved_key_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="set_agent_wallet"):
            identity.set_agent_metadata(
                writer.client, AGENT, "agentWallet", OTHER, from_address=OWNER
            )

    def test_the_reserved_key_is_refused_before_any_rpc_call(self, ident, writer):
        with pytest.raises(IdentityWriteError):
            identity.set_agent_metadata(
                writer.client, AGENT, "agentWallet", OTHER, from_address=OWNER
            )
        writer.client.identity.functions.isAuthorizedOrOwner.assert_not_called()

    def test_an_empty_key_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="cannot be empty"):
            identity.set_agent_metadata(writer.client, AGENT, " ", "v", from_address=OWNER)


# ---- transfer ----


class TestTransferAgent:
    def test_it_encodes_a_safe_transfer_from_the_owner(self, ident, writer):
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        call = only_call(plan)
        assert call["data"].startswith(
            selector(IDENTITY_REGISTRY_ABI, "safeTransferFrom", "address,address,uint256")
        )
        assert plan["summary"]["current_owner"] == OWNER
        assert plan["summary"]["new_owner"] == Web3.to_checksum_address(CLIENT_B)

    def test_the_from_argument_is_the_owner_not_the_sender(self, ident, writer):
        # An approved operator transfers on the owner's behalf, so `from` in
        # safeTransferFrom is the owner. Encoding the sender there reverts.
        identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OTHER)
        args = writer.client.identity.encode_abi.call_args.kwargs["args"]
        assert args[0] == OWNER
        assert args[1] == Web3.to_checksum_address(CLIENT_B)

    def test_an_operator_transfer_is_called_out(self, ident, writer):
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OTHER)
        assert any("on behalf of the owner" in w for w in plan["summary"]["warnings"])

    def test_the_zero_address_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="burn"):
            identity.transfer_agent(writer.client, AGENT, "0x" + "00" * 20, from_address=OWNER)

    def test_transferring_to_the_current_owner_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="already owned"):
            identity.transfer_agent(writer.client, AGENT, OWNER, from_address=OWNER)

    def test_a_malformed_recipient_is_refused(self, ident, writer):
        with pytest.raises(IdentityWriteError, match="not a valid Ethereum address"):
            identity.transfer_agent(writer.client, AGENT, "nope", from_address=OWNER)

    def test_the_irreversibility_is_stated(self, ident, writer):
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        assert any("cannot be undone" in w for w in plan["summary"]["warnings"])

    def test_a_contract_recipient_is_warned_about_onerc721received(
        self, ident, writer, mock_web3
    ):
        """The failure a plan cannot see and the calldata does not hint at.

        safeTransferFrom calls onERC721Received on any recipient with code and
        reverts unless it answers. A smart account that does not implement it
        simply cannot hold an agent, and there is nothing in
        `safeTransferFrom(owner, recipient, 412)` that says so.
        """
        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        warnings = " ".join(plan["summary"]["warnings"])
        assert "onERC721Received" in warnings
        assert "ERC721InvalidReceiver" in warnings

    def test_a_delegated_recipient_is_warned_too(self, ident, writer, mock_web3):
        # _checkOnERC721Received keys off code.length > 0, and an EIP-7702
        # delegation designator is code. Whether the call is answered is then
        # the delegate's business.
        mock_web3.w3.eth.get_code.return_value = b"\xef\x01\x00" + b"\x11" * 20
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        assert any("EIP-7702" in w for w in plan["summary"]["warnings"])

    def test_an_eoa_recipient_is_not_warned(self, ident, writer, mock_web3):
        mock_web3.w3.eth.get_code.return_value = b""
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        assert not any("onERC721Received" in w for w in plan["summary"]["warnings"])

    def test_the_agent_wallet_being_cleared_is_stated(self, ident, writer):
        """A transfer clears agentWallet, and the plan has to say so.

        IdentityRegistryUpgradeable overrides ERC-721's `_update` to blank
        `_metadata[tokenId]["agentWallet"]` on any transfer that is not a mint.
        The point is that a wallet the old owner proved control of must not
        carry over. So the new owner inherits an agent with *no* operational
        wallet and has to bind one -- which needs that wallet's signature.
        """
        plan = identity.transfer_agent(writer.client, AGENT, CLIENT_B, from_address=OWNER)
        assert any("clears agent" in w for w in plan["summary"]["warnings"])
        assert any("set_agent_wallet" in w for w in plan["summary"]["warnings"])


# ---- the toolkit surface ----


class TestTools:
    def test_the_write_tools_are_registered(self, tools):
        assert {
            "register_agent",
            "parse_registration_receipt",
            "set_agent_uri",
            "set_agent_metadata",
            "transfer_agent",
        } <= set(tools)

    def test_registration_works_through_the_tool(self, ident, wtools):
        plan = wtools["register_agent"].invoke({"agent_uri": URI})
        assert plan["summary"]["agent_id"] is None
        assert plan["summary"]["owner"] == OWNER
        assert plan["transactions"] is None

    def test_the_receipt_round_trip_works_through_the_tools(self, ident, writer, wtools):
        wtools["register_agent"].invoke({"agent_uri": URI})
        receipt = {"logs": [registered_log(writer.client, 4242, URI, OWNER)]}
        assert (
            wtools["parse_registration_receipt"].invoke({"receipt": receipt})["agent_id"]
            == 4242
        )

    def test_the_reserved_key_error_reaches_the_model_readably(self, ident, wtools):
        with pytest.raises(ToolException, match="set_agent_wallet"):
            wtools["set_agent_metadata"].invoke(
                {"agent": str(AGENT), "key": "agentWallet", "value": OTHER}
            )

    def test_an_unauthorised_write_reaches_the_model_readably(self, ident, wtools):
        ident.set_authorized(False)
        with pytest.raises(ToolException, match="cannot change the URI of"):
            wtools["set_agent_uri"].invoke({"agent": str(AGENT), "new_uri": URI})

    def test_agent_zero_is_writable(self, ident, wtools):
        # Agent 0 is real -- registered on Base and Sepolia -- and was rejected
        # by this package until 2026-08-19.
        plan = wtools["set_agent_uri"].invoke({"agent": "0", "new_uri": URI})
        assert plan["summary"]["agent_id"] == 0

    def test_plans_survive_a_transcript(self, ident, wtools):
        plan = wtools["set_agent_metadata"].invoke(
            {"agent": str(AGENT), "key": "k", "value": "0xdead", "encoding": "hex"}
        )
        assert json.loads(json.dumps(plan))["summary"]["value_hex"] == "0xdead"


# Measured on Base mainnet 2026-08-19 via eth_estimateGas, from the real owner
# of agent 1. The fallback only applies when estimation is off or a plan's
# prerequisite is not yet mined, but in exactly those cases an under-estimate
# burns the fee and reverts.
MEASURED_WORST_CASE = {
    "register": 226_219,  # a URI plus two metadata entries
    "set_agent_uri": 421_102,  # replacing agent 1's 2.3KB data: URI
    "transfer_agent": 77_015,  # safeTransferFrom to an EOA
}


@pytest.mark.parametrize(("key", "measured"), sorted(MEASURED_WORST_CASE.items()))
def test_the_static_gas_fallback_covers_what_was_measured(key, measured):
    """The fallbacks are sized from real estimates, not from reasoning.

    set_agent_uri is the one that was wrong: it was 120_000, and its true cost
    tracks the larger of the old and new URI -- however many storage slots
    either occupies. Any established agent would have run out of gas.
    """
    assert DEFAULT_GAS[key] > measured, key


def test_metadata_has_a_fallback_but_cannot_have_a_correct_one():
    # 58k for six bytes, 809k for a kilobyte. No constant covers this, which is
    # why estimation is on by default and the entry is documented as a floor.
    assert "set_metadata" in DEFAULT_GAS
