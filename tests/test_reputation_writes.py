"""
Reputation writes: plans, not broadcasts, and never one that must revert.

Three properties are pinned here.

  * **The self-feedback guard is preflighted** (§8.3). `giveFeedback` reverts
    for the agent's owner *and* for any ERC-721 operator it approved, so the
    check has to happen before calldata exists. A plan that is certain to fail
    is worse than an error: it costs a fee and reads to a model as though the
    write went out.
  * **Bounds are checked locally.** valueDecimals <= 18, |value| <= 1e38, the
    0-100 range on give_rating, 1-based indexes, a non-empty response URI.
    Every one of these is a contract `require`, and hearing it as a sentence
    beats hearing it as a revert one RPC round trip later.
  * **Nothing is sent.** Each tool returns an execution plan. The calldata is
    encoded by a real offline Contract in the mocks, so the selectors asserted
    below are the ones a node would dispatch on.
"""

import pytest
from eth_utils.abi import function_signature_to_4byte_selector
from langchain_core.tools import ToolException
from web3 import Web3

from langchain_erc8004.abis import REPUTATION_REGISTRY_ABI
from langchain_erc8004.client import AgentNotFound
from langchain_erc8004.plans import DEFAULT_GAS, ROLE_ACTION
from langchain_erc8004.registries import reputation
from langchain_erc8004.registries.reputation import (
    FeedbackQueryError,
    FeedbackWriteError,
    SelfFeedbackError,
)
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import (
    CLIENT_A,
    CLIENT_B,
    IdentityEnv,
    ReputationEnv,
    selector,
)

AGENT = 412
SENDER = Web3.to_checksum_address(CLIENT_B)
DOC = "ipfs://bafkreiabc"
HASH = "0x" + "ab" * 32


@pytest.fixture
def rep(mock_web3):
    return ReputationEnv(mock_web3)


@pytest.fixture
def ident(mock_web3):
    """The identity registry, with the sender *not* controlling the agent."""
    env = IdentityEnv(mock_web3)
    env.set_authorized(False)
    return env


@pytest.fixture
def writer(mock_web3, rep, ident):
    """A toolkit bound to a sender, in calls mode -- no nonce or gas RPC."""
    return ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="calls", from_address=SENDER)


@pytest.fixture
def wtools(writer):
    return {t.name: t for t in writer.get_tools()}


def only_call(plan: dict) -> dict:
    assert len(plan["calls"]) == 1
    return plan["calls"][0]


# ---- the self-feedback guard (§8.3) ----


class TestSelfFeedbackGuard:
    def test_an_owner_cannot_rate_its_own_agent(self, rep, ident, writer):
        ident.set_authorized(True)
        with pytest.raises(SelfFeedbackError) as err:
            reputation.give_rating(writer.client, AGENT, 100, from_address=SENDER)
        assert "self-feedback" in str(err.value)
        # Named explicitly, because the owner is the obvious case and the
        # operator is the one that surprises people.
        assert "operator" in str(err.value)

    def test_nothing_is_encoded_when_the_guard_trips(self, rep, ident, writer):
        ident.set_authorized(True)
        with pytest.raises(SelfFeedbackError):
            reputation.give_rating(writer.client, AGENT, 100, from_address=SENDER)
        writer.client.reputation.encode_abi.assert_not_called()

    def test_an_unrelated_sender_may_rate(self, rep, ident, writer):
        plan = reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER)
        assert plan["summary"]["action"] == "give_feedback"
        assert plan["calls"]

    def test_a_missing_agent_is_reported_as_missing_not_as_self_feedback(
        self, rep, ident, writer
    ):
        # isAuthorizedOrOwner reverts with ERC721NonexistentToken for an
        # unregistered agent, so one call answers both questions -- and the two
        # answers call for completely different fixes.
        ident.set_missing(AGENT, "isAuthorizedOrOwner")
        with pytest.raises(AgentNotFound):
            reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER)

    def test_the_guard_runs_against_the_sender_not_the_toolkit_default(
        self, rep, ident, writer
    ):
        reputation.give_rating(writer.client, AGENT, 90, from_address=CLIENT_A)
        called = writer.client.identity.functions.isAuthorizedOrOwner.call_args[0]
        assert called == (Web3.to_checksum_address(CLIENT_A), AGENT)


# ---- give_rating, the common case ----


class TestGiveRating:
    def test_it_encodes_a_starred_whole_number(self, rep, ident, writer):
        plan = reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER)
        summary = plan["summary"]
        assert summary["value"] == 90
        assert summary["value_decimals"] == 0
        assert summary["human_value"] == "90"
        assert summary["tag1"] == "starred"

    def test_the_calldata_is_real_and_targets_the_reputation_registry(
        self, rep, ident, writer
    ):
        call = only_call(reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER))
        expected = selector(
            REPUTATION_REGISTRY_ABI,
            "giveFeedback",
            "uint256,int128,uint8,string,string,string,string,bytes32",
        )
        assert call["data"].startswith(expected)
        assert call["to"] == writer.client.reputation_registry
        assert call["value"] == 0
        assert call["role"] == ROLE_ACTION
        assert call["gas_key"] == "give_feedback"

    @pytest.mark.parametrize("score", [0, 50, 100])
    def test_the_whole_range_is_accepted(self, rep, ident, writer, score):
        assert reputation.give_rating(writer.client, AGENT, score, from_address=SENDER)

    @pytest.mark.parametrize("score", [-1, 101, 5000])
    def test_out_of_range_scores_are_refused(self, rep, ident, writer, score):
        # The contract would happily store 5000 under the `starred` tag, and
        # every reader would then interpret it on a 0-100 scale.
        with pytest.raises(FeedbackWriteError, match="between 0 and 100"):
            reputation.give_rating(writer.client, AGENT, score, from_address=SENDER)

    def test_a_fractional_score_is_refused_with_the_fix(self, rep, ident, writer):
        with pytest.raises(FeedbackWriteError) as err:
            reputation.give_rating(writer.client, AGENT, 87.5, from_address=SENDER)  # type: ignore[arg-type]
        assert "value_decimals" in str(err.value)

    def test_booleans_are_not_scores(self, rep, ident, writer):
        # bool is an int in Python, so True would otherwise encode as 1.
        with pytest.raises(FeedbackWriteError):
            reputation.give_rating(writer.client, AGENT, True, from_address=SENDER)  # type: ignore[arg-type]


# ---- give_feedback, the full form ----


class TestGiveFeedback:
    def test_fixed_point_values_round_trip(self, rep, ident, writer):
        plan = reputation.give_feedback(
            writer.client, AGENT, 9977, 2, from_address=SENDER, tag1="uptime", tag2="week"
        )
        summary = plan["summary"]
        assert (summary["value"], summary["value_decimals"]) == (9977, 2)
        assert summary["human_value"] == "99.77"
        assert (summary["tag1"], summary["tag2"]) == ("uptime", "week")

    def test_a_decimal_value_is_refused_with_the_fixed_point_form(self, rep, ident, writer):
        # The mistake that silently loses precision: int128 has no fractional
        # part, so 87.6 has to arrive as 876 with value_decimals=1.
        with pytest.raises(FeedbackWriteError) as err:
            reputation.give_feedback(writer.client, AGENT, 87.6, from_address=SENDER)  # type: ignore[arg-type]
        assert "value=876" in str(err.value)

    @pytest.mark.parametrize("decimals", [-1, 19, 255])
    def test_value_decimals_is_bounded(self, rep, ident, writer, decimals):
        with pytest.raises(FeedbackWriteError, match="between 0 and 18"):
            reputation.give_feedback(writer.client, AGENT, 1, decimals, from_address=SENDER)

    def test_the_int128_magnitude_bound_is_enforced_locally(self, rep, ident, writer):
        assert reputation.give_feedback(writer.client, AGENT, 10**38, from_address=SENDER)
        with pytest.raises(FeedbackWriteError, match="1e38"):
            reputation.give_feedback(writer.client, AGENT, 10**38 + 1, from_address=SENDER)

    def test_negative_values_are_legal(self, rep, ident, writer):
        plan = reputation.give_feedback(
            writer.client, AGENT, -50, from_address=SENDER, tag1="pnl"
        )
        assert plan["summary"]["human_value"] == "-50"

    def test_untagged_feedback_warns_that_readers_will_miss_it(self, rep, ident, writer):
        plan = reputation.give_feedback(writer.client, AGENT, 90, from_address=SENDER)
        assert any("No tag1" in w for w in plan["summary"]["warnings"])

    def test_a_tagged_write_does_not(self, rep, ident, writer):
        plan = reputation.give_feedback(
            writer.client, AGENT, 90, from_address=SENDER, tag1="starred"
        )
        assert not any("No tag1" in w for w in plan["summary"]["warnings"])

    def test_permanence_is_always_stated(self, rep, ident, writer):
        plan = reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER)
        assert any("permanent" in w for w in plan["summary"]["warnings"])


class TestFeedbackDocument:
    def test_a_uri_and_hash_are_carried(self, rep, ident, writer):
        plan = reputation.give_feedback(
            writer.client,
            AGENT,
            90,
            from_address=SENDER,
            tag1="starred",
            feedback_uri=DOC,
            feedback_hash=HASH,
        )
        summary = plan["summary"]
        assert summary["feedback_uri"] == DOC
        assert summary["feedback_hash"] == HASH

    def test_a_uri_without_a_hash_is_allowed_and_explained(self, rep, ident, writer):
        # Permitted by the spec, and the norm for ipfs://, where the CID
        # already commits to the content.
        plan = reputation.give_feedback(
            writer.client, AGENT, 90, from_address=SENDER, tag1="s", feedback_uri=DOC
        )
        assert plan["summary"]["feedback_hash"] is None
        assert any("cannot verify" in w for w in plan["summary"]["warnings"])

    def test_a_hash_without_a_uri_is_refused(self, rep, ident, writer):
        with pytest.raises(FeedbackWriteError, match="nobody can fetch"):
            reputation.give_feedback(
                writer.client, AGENT, 90, from_address=SENDER, feedback_hash=HASH
            )

    @pytest.mark.parametrize("bad", ["0xdead", "not-hex", "0x" + "ab" * 33])
    def test_a_malformed_hash_is_refused(self, rep, ident, writer, bad):
        with pytest.raises(FeedbackWriteError):
            reputation.give_feedback(
                writer.client,
                AGENT,
                90,
                from_address=SENDER,
                feedback_uri=DOC,
                feedback_hash=bad,
            )


# ---- revoking your own feedback ----


class TestRevokeFeedback:
    def test_it_encodes_a_revocation(self, rep, ident, writer):
        rep.store.give(AGENT, SENDER, 90, 0, "starred")
        plan = reputation.revoke_feedback(writer.client, AGENT, 1, from_address=SENDER)
        call = only_call(plan)
        assert call["data"].startswith(selector(REPUTATION_REGISTRY_ABI, "revokeFeedback"))
        assert plan["summary"]["revoking"]["value"] == 90

    def test_index_zero_is_refused(self, rep, ident, writer):
        with pytest.raises(FeedbackQueryError, match="start at 1"):
            reputation.revoke_feedback(writer.client, AGENT, 0, from_address=SENDER)

    def test_an_index_you_never_wrote_is_refused(self, rep, ident, writer):
        # Indexes are per sender, so this is "you have written nothing here",
        # not "that entry does not exist".
        with pytest.raises(FeedbackQueryError, match="never left feedback"):
            reputation.revoke_feedback(writer.client, AGENT, 1, from_address=SENDER)

    def test_someone_elses_entry_is_not_yours_to_revoke(self, rep, ident, writer):
        # CLIENT_A wrote entry 1; the contract indexes revokeFeedback by
        # msg.sender, so SENDER has no entry 1 at all.
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        with pytest.raises(FeedbackQueryError, match="never left feedback"):
            reputation.revoke_feedback(writer.client, AGENT, 1, from_address=SENDER)

    def test_an_out_of_range_index_names_the_real_range(self, rep, ident, writer):
        rep.store.give(AGENT, SENDER, 90, 0, "starred")
        with pytest.raises(FeedbackQueryError, match="valid indexes are 1..1"):
            reputation.revoke_feedback(writer.client, AGENT, 4, from_address=SENDER)

    def test_revoking_twice_is_refused_before_the_revert(self, rep, ident, writer):
        rep.store.give(AGENT, SENDER, 90, 0, "starred", revoked=True)
        with pytest.raises(FeedbackWriteError, match="already revoked"):
            reputation.revoke_feedback(writer.client, AGENT, 1, from_address=SENDER)


# ---- responding to feedback ----


class TestAppendResponse:
    def test_it_encodes_a_response(self, rep, ident, writer):
        rep.store.give(AGENT, CLIENT_A, 40, 0, "starred")
        plan = reputation.append_response(
            writer.client, AGENT, CLIENT_A, 1, DOC, from_address=SENDER
        )
        call = only_call(plan)
        assert call["data"].startswith(selector(REPUTATION_REGISTRY_ABI, "appendResponse"))
        assert plan["summary"]["answering"]["value"] == 40
        assert plan["summary"]["client"] == Web3.to_checksum_address(CLIENT_A)

    @pytest.mark.parametrize("uri", ["", "   ", None])
    def test_an_empty_uri_is_refused(self, rep, ident, writer, uri):
        rep.store.give(AGENT, CLIENT_A, 40)
        with pytest.raises(FeedbackWriteError, match="cannot be empty"):
            reputation.append_response(
                writer.client, AGENT, CLIENT_A, 1, uri, from_address=SENDER
            )

    def test_responding_to_a_nonexistent_entry_is_refused(self, rep, ident, writer):
        with pytest.raises(FeedbackQueryError, match="never left feedback"):
            reputation.append_response(
                writer.client, AGENT, CLIENT_A, 1, DOC, from_address=SENDER
            )

    def test_it_says_anyone_may_respond(self, rep, ident, writer):
        # The registry does not check that the responder owns the agent, and a
        # reader who assumes otherwise would treat any reply as authoritative.
        rep.store.give(AGENT, CLIENT_A, 40)
        plan = reputation.append_response(
            writer.client, AGENT, CLIENT_A, 1, DOC, from_address=SENDER
        )
        assert any("Anyone may respond" in w for w in plan["summary"]["warnings"])


# ---- the sender ----


class TestSender:
    def test_a_missing_sender_says_how_to_supply_one(self, rep, ident, mock_web3):
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="calls")
        with pytest.raises(FeedbackWriteError, match="from_address"):
            reputation.give_rating(kit.client, AGENT, 90)

    def test_the_toolkit_default_is_used(self, rep, ident, wtools):
        plan = wtools["give_rating"].invoke({"agent": str(AGENT), "score": 90})
        assert plan["summary"]["from"] == SENDER

    def test_a_per_call_sender_overrides_it(self, rep, ident, wtools):
        plan = wtools["give_rating"].invoke(
            {"agent": str(AGENT), "score": 90, "from_address": CLIENT_A}
        )
        assert plan["summary"]["from"] == Web3.to_checksum_address(CLIENT_A)

    def test_a_malformed_sender_is_refused(self, rep, ident, writer):
        with pytest.raises(FeedbackWriteError, match="not a valid Ethereum address"):
            reputation.give_rating(writer.client, AGENT, 90, from_address="nope")


# ---- plan shape ----


class TestPlanShape:
    def test_calls_mode_issues_no_nonce_or_gas_requests(self, rep, ident, writer, wtools):
        # Through the tool, so the toolkit's tx_mode is what applies -- calling
        # the body directly would use its own "eoa" default and prove nothing.
        plan = wtools["give_rating"].invoke({"agent": str(AGENT), "score": 90})
        assert plan["transactions"] is None
        writer.client.w3.eth.get_transaction_count.assert_not_called()
        writer.client.w3.eth.estimate_gas.assert_not_called()
        writer.client.w3.eth.get_block.assert_not_called()

    def test_eoa_mode_renders_a_signable_transaction(self, mock_web3, rep, ident):
        mock_web3.enable_eoa()
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", from_address=SENDER)
        plan = reputation.give_rating(
            kit.client, AGENT, 90, from_address=SENDER, tx_mode="eoa", gas_cfg=kit.gas_cfg
        )
        tx = plan["transactions"][0]
        assert tx["from"] == SENDER
        assert tx["to"] == kit.client.reputation_registry
        assert tx["nonce"] == 7
        assert tx["chainId"] == 8453
        assert tx["gas"] == int(40_000 * 1.25)

    def test_the_static_fallback_is_the_give_feedback_limit(self, mock_web3, rep, ident):
        # Feedback stores two strings and emits three more, so it must not
        # fall back to a limit sized for a plain transfer.
        assert DEFAULT_GAS["give_feedback"] == 250_000
        mock_web3.enable_eoa()
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", estimate_gas=False)
        plan = reputation.give_rating(
            kit.client, AGENT, 90, from_address=SENDER, tx_mode="eoa", gas_cfg=kit.gas_cfg
        )
        assert plan["transactions"][0]["gas"] == DEFAULT_GAS["give_feedback"]
        assert plan["gas_estimated"] == [False]

    def test_a_plan_survives_being_written_to_a_transcript(self, rep, ident, wtools):
        import json

        plan = wtools["give_feedback"].invoke(
            {
                "agent": str(AGENT),
                "value": 9977,
                "value_decimals": 2,
                "tag1": "uptime",
                "feedback_uri": DOC,
                "feedback_hash": HASH,
            }
        )
        # bytes32 arguments are the easy way to break this: they must be hex
        # in the summary, not raw bytes.
        assert json.loads(json.dumps(plan))["summary"]["feedback_hash"] == HASH

    def test_nothing_is_ever_broadcast(self, rep, ident, writer):
        reputation.give_rating(writer.client, AGENT, 90, from_address=SENDER)
        assert not writer.client.w3.eth.send_raw_transaction.called
        assert not writer.client.w3.eth.send_transaction.called


# ---- the toolkit surface ----


class TestTools:
    def test_the_write_tools_are_registered(self, tools):
        assert {
            "give_rating",
            "give_feedback",
            "revoke_feedback",
            "append_response",
        } <= set(tools)

    def test_the_self_feedback_error_reaches_the_model_readably(self, rep, ident, wtools):
        ident.set_authorized(True)
        with pytest.raises(ToolException) as err:
            wtools["give_rating"].invoke({"agent": str(AGENT), "score": 100})
        assert "self-feedback" in str(err.value)

    def test_a_full_write_works_through_the_tool(self, rep, ident, wtools):
        plan = wtools["give_feedback"].invoke(
            {
                "agent": str(AGENT),
                "value": 876,
                "value_decimals": 1,
                "tag1": "starred",
            }
        )
        assert plan["summary"]["human_value"] == "87.6"
        assert plan["transactions"] is None

    def test_the_response_tool_answers_a_real_entry(self, rep, ident, wtools):
        rep.store.give(AGENT, CLIENT_A, 40)
        plan = wtools["append_response"].invoke(
            {"agent": str(AGENT), "client": CLIENT_A, "index": 1, "response_uri": DOC}
        )
        assert plan["summary"]["action"] == "append_response"


def test_the_giveFeedback_selector_is_what_we_think_it_is():
    # Pinned against the signature rather than the ABI, so a whitespace or
    # ordering change in the generated ABI cannot quietly move it.
    signature = "giveFeedback(uint256,int128,uint8,string,string,string,string,bytes32)"
    expected = "0x" + function_signature_to_4byte_selector(signature).hex()
    assert (
        selector(
            REPUTATION_REGISTRY_ABI,
            "giveFeedback",
            "uint256,int128,uint8,string,string,string,string,bytes32",
        )
        == expected
    )
