"""
Reputation reads: attribution, arithmetic, and the limits on unbounded views.

The tests that matter most here are not the happy paths. They are:

  * the sybil-resistance invariants (§8.2) -- `clients` is required, every
    entry names its reviewer, the unfiltered path admits what it is, and no
    tool anywhere returns a bare score;
  * `summarise_like_chain` reproducing `getSummary` exactly, including the two
    details a reimplementation gets wrong: truncation toward zero and the
    lowest-wins mode tie-break;
  * chunking a wide client list producing the same answer as one call would.

The contract's behaviour is modelled by tests.web3_mocks.FeedbackStore, which
is a transliteration of the Solidity written independently of the package.
"""

from decimal import Decimal

import pytest
from langchain_core.tools import ToolException
from web3 import Web3

from langchain_erc8004.registries import reputation
from langchain_erc8004.registries.reputation import (
    FeedbackQueryError,
    ReputationConfig,
    human_value,
    normalise_clients,
    summarise_like_chain,
    to_decimal,
)
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import (
    AGENT_OWNER,
    CLIENT_A,
    CLIENT_B,
    CLIENT_C,
    RESPONDER,
    ReputationEnv,
)

AGENT = 412


def _checksum(address: str) -> str:
    return Web3.to_checksum_address(address)


@pytest.fixture
def rep(mock_web3):
    """The reputation registry, backed by an in-memory feedback store."""
    return ReputationEnv(mock_web3)


def entry(**overrides):
    """A feedback entry in the shape summarise_like_chain consumes."""
    base = {"value": 0, "value_decimals": 0, "is_revoked": False}
    return {**base, **overrides}


def many_clients(count: int, start: int = 1) -> list[str]:
    return [f"0x{index:040x}" for index in range(start, start + count)]


# ---- the value model (§8.1) ----


class TestValues:
    @pytest.mark.parametrize(
        ("value", "decimals", "expected"),
        [
            (87, 0, "87"),
            (876, 1, "87.6"),
            (8760, 2, "87.60"),
            (9977, 2, "99.77"),
            (-876, 1, "-87.6"),
            (0, 2, "0.00"),
        ],
    )
    def test_human_value_is_exact(self, value, decimals, expected):
        assert human_value(value, decimals) == expected

    def test_eighteen_decimals_do_not_become_scientific_notation(self):
        # Decimal renders this as "1E-18" by default. A model reading that back
        # is far more likely to mangle it than a run of zeros.
        assert human_value(1, 18) == "0.000000000000000001"

    def test_the_quantity_is_a_decimal_not_a_float(self):
        # 87.6 has no exact binary float. Every average in aggregate.py is
        # built on this, so the exactness has to start here.
        assert to_decimal(876, 1) == Decimal("87.6")
        assert isinstance(to_decimal(876, 1), Decimal)
        # The float route is the thing being avoided: it lands near, not on.
        assert Decimal(876 / 10) != Decimal("87.6")


# ---- reproducing getSummary (§8.4, §11.7) ----


class TestSummariseLikeChain:
    def test_empty_is_zero_not_an_error(self):
        assert summarise_like_chain([]) == (0, 0, 0)

    def test_whole_number_ratings_lose_their_fraction(self):
        # 88, 88, 87 averages to 87.666..., and the modal valueDecimals is 0,
        # so the registry reports 87. This is the headline reason
        # aggregate_feedback exists (§8.4).
        entries = [entry(value=88), entry(value=88), entry(value=87)]
        assert summarise_like_chain(entries) == (3, 87, 0)

    def test_negative_averages_truncate_toward_zero_not_down(self):
        # -88 and -87 average to -87.5. Solidity's / truncates toward zero
        # (-87); Python's // floors (-88). Using // here would be off by one
        # on every negative result.
        entries = [entry(value=-88), entry(value=-87)]
        assert summarise_like_chain(entries) == (2, -87, 0)

    def test_a_tie_on_modal_decimals_keeps_the_lower(self):
        # The contract scans decimalCounts 0..18 taking strictly-greater, so an
        # equal count never displaces the earlier index.
        entries = [
            entry(value=1, value_decimals=0),
            entry(value=1, value_decimals=0),
            entry(value=100, value_decimals=2),
            entry(value=100, value_decimals=2),
        ]
        count, _, decimals = summarise_like_chain(entries)
        assert (count, decimals) == (4, 0)

    def test_mixed_precision_normalises_before_averaging(self):
        # 1 (0dp) and 300 (2dp) are 1 and 3; the average is 2, reported at the
        # modal precision. Both entries tie, so decimals is 0.
        entries = [entry(value=1, value_decimals=0), entry(value=300, value_decimals=2)]
        assert summarise_like_chain(entries) == (2, 2, 0)

    def test_revoked_entries_never_count(self):
        entries = [entry(value=100), entry(value=0, is_revoked=True)]
        assert summarise_like_chain(entries) == (1, 100, 0)

    def test_it_agrees_with_the_contract_on_the_same_data(self, rep, toolkit):
        for index, value in enumerate([90, 85, 77, 100, 61]):
            rep.store.give(AGENT, many_clients(5)[index], value, 0, "starred")
        rep.store.give(AGENT, CLIENT_A, 4321, 2, "starred")
        clients = many_clients(5) + [CLIENT_A]

        on_chain = rep.store.get_summary(AGENT, clients, "starred", "")
        entries = reputation.get_agent_feedback(
            toolkit.client, AGENT, clients, tag1="starred"
        )["feedback"]
        assert summarise_like_chain(entries) == on_chain


# ---- client lists (§8.2, §11.8) ----


class TestNormaliseClients:
    def test_a_filtered_read_with_no_reviewers_is_refused(self):
        with pytest.raises(FeedbackQueryError) as err:
            normalise_clients(None, ReputationConfig(), required=True)
        # The message has to teach the next move, not just say no.
        assert "get_feedback_clients" in str(err.value)
        assert "list_all_feedback" in str(err.value)

    def test_duplicates_are_removed_and_reported(self):
        # Not tidiness: getSummary and readAllFeedback iterate the array as
        # given, so a repeated reviewer is counted repeatedly and their opinion
        # is silently weighted up -- the exact effect reviewer filtering exists
        # to prevent.
        chosen = normalise_clients(
            [CLIENT_A, CLIENT_A, CLIENT_B], ReputationConfig(), required=True
        )
        assert chosen.addresses == [
            _checksum(CLIENT_A),
            _checksum(CLIENT_B),
        ]
        assert "duplicate" in chosen.warnings[0]

    def test_addresses_come_back_checksummed(self):
        chosen = normalise_clients([CLIENT_A.lower()], ReputationConfig(), required=True)
        assert chosen.addresses == [_checksum(CLIENT_A)]

    def test_a_malformed_address_names_itself(self):
        with pytest.raises(FeedbackQueryError, match="not a valid Ethereum address"):
            normalise_clients(["not-an-address"], ReputationConfig(), required=True)

    def test_too_many_reviewers_fails_before_the_rpc_call(self):
        config = ReputationConfig(max_clients=10)
        with pytest.raises(FeedbackQueryError) as err:
            normalise_clients(many_clients(11), config, required=True)
        assert "max_clients=10" in str(err.value)

    def test_the_allowlist_fills_in_when_a_call_names_nobody(self):
        config = ReputationConfig(client_allowlist=(CLIENT_A, CLIENT_B))
        chosen = normalise_clients(None, config, required=True)
        assert chosen.addresses == [_checksum(CLIENT_A), _checksum(CLIENT_B)]
        assert chosen.from_allowlist is True

    def test_an_explicit_list_beats_the_allowlist(self):
        config = ReputationConfig(client_allowlist=(CLIENT_A,))
        chosen = normalise_clients([CLIENT_B], config, required=True)
        assert chosen.addresses == [_checksum(CLIENT_B)]
        assert chosen.from_allowlist is False


# ---- reviewer listings ----


class TestFeedbackClients:
    def test_it_lists_everyone_who_reviewed(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_B, 70)
        rep.store.give(AGENT, CLIENT_A, 95)  # same reviewer twice, listed once

        result = reputation.get_feedback_clients(toolkit.client, AGENT)
        assert result["clients"] == [_checksum(CLIENT_A), _checksum(CLIENT_B)]
        assert result["total_count"] == 2
        assert result["truncated"] is False

    def test_a_long_list_is_trimmed_but_the_count_is_not(self, rep, toolkit):
        for address in many_clients(30):
            rep.store.give(AGENT, address, 50)

        config = ReputationConfig(max_listed_clients=10)
        result = reputation.get_feedback_clients(toolkit.client, AGENT, config=config)
        assert len(result["clients"]) == 10
        assert result["total_count"] == 30
        assert result["truncated"] is True
        assert "The count is complete" in " ".join(result["warnings"])

    def test_no_reviewers_is_not_evidence_the_agent_is_missing(self, rep, toolkit):
        # The Reputation Registry never checks agent existence on reads, so an
        # empty list means "nobody reviewed", not "no such agent". A model
        # given only [] would routinely conclude the second.
        result = reputation.get_feedback_clients(toolkit.client, 999_999)
        assert result["total_count"] == 0
        assert "agent_exists" in " ".join(result["warnings"])


class TestLastIndex:
    def test_a_reviewer_with_history_gets_a_range(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_A, 80)
        result = reputation.get_last_feedback_index(toolkit.client, AGENT, CLIENT_A)
        assert result["last_index"] == 2
        assert result["has_feedback"] is True
        assert result["valid_indexes"] == "1..2"

    def test_zero_is_reported_as_absence_not_as_an_index(self, rep, toolkit):
        result = reputation.get_last_feedback_index(toolkit.client, AGENT, CLIENT_A)
        assert result["last_index"] == 0
        assert result["has_feedback"] is False
        assert result["valid_indexes"] is None


# ---- single entries and 1-indexing (§11.10) ----


class TestReadFeedback:
    def test_it_returns_the_entry_with_its_reviewer(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 9977, 2, "uptime", "week")
        result = reputation.read_feedback(toolkit.client, AGENT, CLIENT_A, 1)
        assert result["feedback"] == {
            "client": _checksum(CLIENT_A),
            "index": 1,
            "value": 9977,
            "value_decimals": 2,
            "human_value": "99.77",
            "tag1": "uptime",
            "tag2": "week",
            "is_revoked": False,
        }

    def test_index_zero_is_rejected_locally(self, rep, toolkit):
        # Zero is a wildcard elsewhere in this registry, so encoding it here
        # would not error -- it would answer a different question.
        with pytest.raises(FeedbackQueryError, match="start at 1"):
            reputation.read_feedback(toolkit.client, AGENT, CLIENT_A, 0)
        assert rep.call_args("readFeedback") == []

    def test_an_out_of_range_index_reports_the_real_range(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_A, 80)
        with pytest.raises(FeedbackQueryError) as err:
            reputation.read_feedback(toolkit.client, AGENT, CLIENT_A, 5)
        assert "valid indexes are 1..2" in str(err.value)

    def test_a_reviewer_who_never_wrote_gets_a_different_message(self, rep, toolkit):
        with pytest.raises(FeedbackQueryError, match="has never left feedback"):
            reputation.read_feedback(toolkit.client, AGENT, CLIENT_A, 1)


# ---- the filtered read (§8.2) ----


class TestAgentFeedback:
    def test_reviewers_are_required(self, rep, toolkit):
        with pytest.raises(FeedbackQueryError):
            reputation.get_agent_feedback(toolkit.client, AGENT)
        assert rep.call_args("readAllFeedback") == []

    def test_every_entry_names_who_wrote_it(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        rep.store.give(AGENT, CLIENT_B, 40, 0, "starred")

        result = reputation.get_agent_feedback(toolkit.client, AGENT, [CLIENT_A, CLIENT_B])
        assert result["filtered_by_client"] is True
        assert {row["client"] for row in result["feedback"]} == {
            _checksum(CLIENT_A),
            _checksum(CLIENT_B),
        }
        assert result["distinct_clients"] == 2

    def test_a_reviewer_outside_the_filter_is_excluded(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_C, 10)
        result = reputation.get_agent_feedback(toolkit.client, AGENT, [CLIENT_A])
        assert result["count"] == 1
        assert result["feedback"][0]["client"] == _checksum(CLIENT_A)

    def test_a_repeated_reviewer_is_not_counted_twice(self, rep, toolkit):
        # Passing [A, A, A] would weight A's feedback three times on-chain.
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_A, 95)
        result = reputation.get_agent_feedback(
            toolkit.client, AGENT, [CLIENT_A, CLIENT_A, CLIENT_A]
        )
        assert result["count"] == 2

    def test_revoked_feedback_is_out_by_default(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_A, 10, revoked=True)

        assert reputation.get_agent_feedback(toolkit.client, AGENT, [CLIENT_A])["count"] == 1
        included = reputation.get_agent_feedback(
            toolkit.client, AGENT, [CLIENT_A], include_revoked=True
        )
        assert included["count"] == 2
        assert included["feedback"][1]["is_revoked"] is True

    def test_tags_filter(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        rep.store.give(AGENT, CLIENT_A, 250, 0, "responseTime")

        result = reputation.get_agent_feedback(
            toolkit.client, AGENT, [CLIENT_A], tag1="starred"
        )
        assert result["count"] == 1
        assert result["tag1"] == "starred"

    def test_mixed_tags_are_flagged_as_incomparable(self, rep, toolkit):
        # "starred" is 0-100 and "responseTime" is milliseconds. Averaging them
        # is the obvious next thing to do with a list and produces nonsense.
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        rep.store.give(AGENT, CLIENT_A, 250, 0, "responseTime")

        result = reputation.get_agent_feedback(toolkit.client, AGENT, [CLIENT_A])
        assert result["distinct_tags"] == ["responseTime", "starred"]
        assert any("not comparable" in warning for warning in result["warnings"])

    def test_no_mixed_tag_warning_once_a_tag_is_chosen(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        rep.store.give(AGENT, CLIENT_A, 250, 0, "responseTime")

        result = reputation.get_agent_feedback(
            toolkit.client, AGENT, [CLIENT_A], tag1="starred"
        )
        assert not any("not comparable" in warning for warning in result["warnings"])

    def test_the_allowlist_supplies_reviewers_and_says_so(self, rep, mock_web3):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_C, 10)
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", client_allowlist=[CLIENT_A])

        result = reputation.get_agent_feedback(kit.client, AGENT, config=kit.reputation_cfg)
        assert result["count"] == 1
        assert result["clients_queried"] == [_checksum(CLIENT_A)]
        assert any("client_allowlist" in warning for warning in result["warnings"])


# ---- chunking (§11.8) ----


class TestChunking:
    def test_a_wide_list_is_split_into_batches(self, rep, toolkit):
        clients = many_clients(60)
        for address in clients:
            rep.store.give(AGENT, address, 50)

        config = ReputationConfig(chunk_size=25, max_clients=200)
        result = reputation.get_agent_feedback(toolkit.client, AGENT, clients, config=config)
        batches = rep.call_args("readAllFeedback")
        assert [len(args[1]) for args in batches] == [25, 25, 10]
        assert result["rpc_calls"] == 3

    def test_the_merged_result_matches_one_unchunked_call(self, rep, toolkit):
        clients = many_clients(60)
        for index, address in enumerate(clients):
            rep.store.give(AGENT, address, 50 + index, 0, "starred")

        chunked = reputation.get_agent_feedback(
            toolkit.client, AGENT, clients, config=ReputationConfig(chunk_size=25)
        )
        whole = reputation.get_agent_feedback(
            toolkit.client, AGENT, clients, config=ReputationConfig(chunk_size=1000)
        )
        assert chunked["count"] == whole["count"] == 60
        assert chunked["feedback"] == whole["feedback"]

    def test_an_empty_list_is_one_call_not_zero(self, rep, toolkit):
        # The unfiltered path sends [] deliberately -- that is the contract's
        # "every client" wildcard. Chunking an empty sequence yields no
        # batches, which would silently return nothing at all.
        rep.store.give(AGENT, CLIENT_A, 90)
        result = reputation.list_all_feedback(toolkit.client, AGENT)
        assert result["rpc_calls"] == 1
        assert result["count"] == 1


# ---- the unfiltered path (§8.2) ----


class TestListAllFeedback:
    def test_it_admits_it_is_unfiltered(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90)
        result = reputation.list_all_feedback(toolkit.client, AGENT)
        assert result["filtered_by_client"] is False
        assert result["clients_queried"] is None
        joined = " ".join(result["warnings"])
        assert "unfiltered" in joined
        assert "not evidence of quality" in joined

    def test_it_returns_reviewers_no_allowlist_would_include(self, rep, mock_web3):
        rep.store.give(AGENT, CLIENT_A, 90)
        rep.store.give(AGENT, CLIENT_C, 100)
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", client_allowlist=[CLIENT_A])

        result = reputation.list_all_feedback(kit.client, AGENT, config=kit.reputation_cfg)
        assert result["count"] == 2
        assert result["filtered_by_client"] is False


# ---- the on-chain summary (§8.4) ----


class TestFeedbackSummary:
    def test_it_passes_through_to_the_contract(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 88, 0, "starred")
        rep.store.give(AGENT, CLIENT_B, 88, 0, "starred")
        rep.store.give(AGENT, CLIENT_C, 87, 0, "starred")

        result = reputation.get_feedback_summary(
            toolkit.client, AGENT, [CLIENT_A, CLIENT_B, CLIENT_C], tag1="starred"
        )
        assert result["count"] == 3
        assert result["summary_value"] == 87
        assert result["average"] == "87"
        assert result["source"] == "on-chain getSummary"
        assert result["rpc_calls"] == 1

    def test_the_lost_fraction_is_announced(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 88, 0, "starred")
        rep.store.give(AGENT, CLIENT_B, 87, 0, "starred")
        result = reputation.get_feedback_summary(
            toolkit.client, AGENT, [CLIENT_A, CLIENT_B], tag1="starred"
        )
        assert any("truncates" in warning for warning in result["warnings"])

    def test_a_wide_list_is_recomputed_and_still_matches(self, rep, toolkit):
        # getSummary cannot be split and merged: each chunk's value is already
        # truncated, so averaging the chunks is not the average. The local path
        # replays the contract's arithmetic over the whole set instead, and
        # must land on exactly the number one big call would have returned.
        clients = many_clients(60)
        for index, address in enumerate(clients):
            rep.store.give(AGENT, address, 40 + index, 0, "starred")
        rep.store.give(AGENT, CLIENT_A, 12345, 2, "starred")
        every = clients + [CLIENT_A]

        expected = rep.store.get_summary(AGENT, every, "starred", "")
        result = reputation.get_feedback_summary(
            toolkit.client,
            AGENT,
            every,
            tag1="starred",
            config=ReputationConfig(chunk_size=25, max_clients=200),
        )
        assert (
            result["count"],
            result["summary_value"],
            result["summary_value_decimals"],
        ) == expected
        assert result["source"] == "recomputed locally from readAllFeedback"
        assert rep.call_args("getSummary") == []

    def test_no_matching_feedback_is_not_a_rating_of_zero(self, rep, toolkit):
        result = reputation.get_feedback_summary(toolkit.client, AGENT, [CLIENT_A])
        assert result["count"] == 0
        assert result["average"] is None
        assert any("absence of data" in warning for warning in result["warnings"])

    def test_an_untagged_summary_warns_about_mixing_scales(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        result = reputation.get_feedback_summary(toolkit.client, AGENT, [CLIENT_A])
        assert any("different scales" in warning for warning in result["warnings"])

    def test_reviewers_are_required_here_too(self, rep, toolkit):
        with pytest.raises(FeedbackQueryError):
            reputation.get_feedback_summary(toolkit.client, AGENT)
        assert rep.call_args("getSummary") == []


# ---- responses and wildcards (§11.10) ----


class TestResponseCount:
    def test_no_arguments_counts_every_response(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 10)
        rep.store.give(AGENT, CLIENT_B, 20)
        rep.store.respond(AGENT, CLIENT_A, 1, RESPONDER)
        rep.store.respond(AGENT, CLIENT_B, 1, RESPONDER)

        result = reputation.get_response_count(toolkit.client, AGENT)
        assert result["count"] == 2
        assert result["client"] is None
        assert "every reviewer" in result["scope"]

    def test_a_reviewer_alone_counts_all_of_their_entries(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 10)
        rep.store.give(AGENT, CLIENT_A, 20)
        rep.store.respond(AGENT, CLIENT_A, 1, RESPONDER)
        rep.store.respond(AGENT, CLIENT_A, 2, RESPONDER)
        rep.store.respond(AGENT, CLIENT_B, 1, RESPONDER)

        result = reputation.get_response_count(toolkit.client, AGENT, CLIENT_A)
        assert result["count"] == 2

    def test_a_reviewer_and_index_narrows_to_one_entry(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 10)
        rep.store.give(AGENT, CLIENT_A, 20)
        rep.store.respond(AGENT, CLIENT_A, 1, RESPONDER)
        rep.store.respond(AGENT, CLIENT_A, 2, RESPONDER)

        result = reputation.get_response_count(toolkit.client, AGENT, CLIENT_A, 2)
        assert result["count"] == 1
        assert result["index"] == 2

    def test_an_index_without_a_reviewer_is_refused(self, rep, toolkit):
        # The contract ignores feedbackIndex when clientAddress is zero, so
        # this would quietly answer "every response on the agent" instead.
        with pytest.raises(FeedbackQueryError, match="no reviewer"):
            reputation.get_response_count(toolkit.client, AGENT, None, 3)
        assert rep.call_args("getResponseCount") == []

    def test_a_negative_index_is_refused(self, rep, toolkit):
        with pytest.raises(FeedbackQueryError, match="cannot be negative"):
            reputation.get_response_count(toolkit.client, AGENT, CLIENT_A, -1)

    def test_responders_filter(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 10)
        rep.store.respond(AGENT, CLIENT_A, 1, RESPONDER)
        rep.store.respond(AGENT, CLIENT_A, 1, AGENT_OWNER)

        result = reputation.get_response_count(toolkit.client, AGENT, CLIENT_A, 0, [RESPONDER])
        assert result["count"] == 1


# ---- the toolkit surface ----


class TestTools:
    def test_the_reputation_tools_are_registered(self, tools):
        assert {
            "get_feedback_clients",
            "get_agent_feedback",
            "list_all_feedback",
            "get_feedback_summary",
            "read_feedback",
            "get_last_feedback_index",
            "get_response_count",
        } <= set(tools)

    def test_no_tool_offers_an_unattributed_score(self, tools):
        # §8.2's hard rule. A single number with no reviewer behind it is
        # exactly what a sybil attack manufactures, so the shape must not exist
        # -- not even as a convenience.
        for name in tools:
            assert "score" not in name
            assert name not in {"get_agent_reputation", "get_agent_rating"}

    def test_the_missing_clients_error_reaches_the_model_readably(self, rep, tools):
        # FeedbackQueryError is an ERC8004Error, so _rpc_errors passes its text
        # through rather than wrapping it in another layer of framing.
        with pytest.raises(ToolException) as err:
            tools["get_agent_feedback"].invoke({"agent": str(AGENT)})
        assert "get_feedback_clients" in str(err.value)

    def test_a_filtered_read_works_through_the_tool(self, rep, tools):
        rep.store.give(AGENT, CLIENT_A, 876, 1, "starred")
        result = tools["get_agent_feedback"].invoke(
            {"agent": str(AGENT), "clients": [CLIENT_A], "tag1": "starred"}
        )
        assert result["count"] == 1
        assert result["feedback"][0]["human_value"] == "87.6"

    def test_the_unfiltered_tool_needs_no_clients(self, rep, tools):
        rep.store.give(AGENT, CLIENT_A, 90)
        result = tools["list_all_feedback"].invoke({"agent": str(AGENT)})
        assert result["filtered_by_client"] is False

    def test_a_qualified_reference_for_another_chain_is_rejected(self, rep, tools):
        with pytest.raises(ToolException):
            tools["get_feedback_clients"].invoke(
                {"agent": "eip155:10:0x8004A169FB4a3325136EB29fA0ceB6D2e539a432:412"}
            )

    def test_the_allowlist_reaches_the_config(self, mock_web3):
        kit = ERC8004Toolkit(
            rpc_url="http://fake-rpc",
            client_allowlist=[CLIENT_A],
            max_clients=50,
            feedback_chunk_size=5,
            max_listed_clients=7,
        )
        assert kit.reputation_cfg.client_allowlist == (CLIENT_A,)
        assert kit.reputation_cfg.max_clients == 50
        assert kit.reputation_cfg.chunk_size == 5
        assert kit.reputation_cfg.max_listed_clients == 7
