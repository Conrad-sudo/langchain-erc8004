"""
Client-side aggregation: exact arithmetic, and refusing to average nonsense.

Two things are being defended here.

The first is precision. The registry's `getSummary` truncates its average to
the most common `valueDecimals` in the set, which for whole-number ratings
means it discards the fraction entirely -- the reason this module exists. Every
number it produces must be exact where exactness is possible, and stated to a
declared precision where it is not.

The second is meaning. `tag1` carries the scale, so a set spanning several tags
has no single average worth reporting. The overall block is withheld rather
than computed, and the per-tag breakdown is returned regardless.
"""

from decimal import Decimal

import pytest
from langchain_core.tools import ToolException

from langchain_erc8004.aggregate import aggregate_entries, aggregate_feedback
from langchain_erc8004.registries.reputation import (
    FeedbackQueryError,
    ReputationConfig,
    summarise_like_chain,
    to_decimal,
)
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import CLIENT_A, CLIENT_B, CLIENT_C, ReputationEnv

AGENT = 412


@pytest.fixture
def rep(mock_web3):
    return ReputationEnv(mock_web3)


def entry(value, decimals=0, tag1="starred", client=CLIENT_A, revoked=False, index=1):
    """A feedback entry in the shape registries.reputation produces."""
    return {
        "client": client,
        "index": index,
        "value": value,
        "value_decimals": decimals,
        "human_value": "",
        "tag1": tag1,
        "tag2": "",
        "is_revoked": revoked,
    }


# ---- the fraction getSummary throws away (§8.4, §11.7) ----


class TestPrecision:
    def test_the_average_keeps_the_fraction(self):
        # The headline case. 88, 88, 87 averages to 87.666...; the registry
        # reports 87 because the modal valueDecimals is 0. Two agents that both
        # round to 87 are indistinguishable on-chain and not here.
        result = aggregate_entries([entry(88), entry(88), entry(87)])
        assert result["overall"]["mean"] == "87.67"
        assert result["on_chain_equivalent"]["average"] == "87"

    def test_median_min_and_max_are_exact_not_rounded(self):
        result = aggregate_entries([entry(1), entry(2), entry(100)])
        stats = result["overall"]
        assert (stats["median"], stats["min"], stats["max"]) == ("2", "1", "100")

    def test_an_even_count_medians_to_a_half(self):
        # Halving a decimal is exact, so this is 87.5 and not 87 or 88.
        result = aggregate_entries([entry(87), entry(88)])
        assert result["overall"]["median"] == "87.5"

    def test_precision_follows_the_finest_value_in_the_set(self):
        # A set carrying 2-decimal values deserves more than 2 places out.
        result = aggregate_entries([entry(9977, 2), entry(9900, 2)])
        assert result["precision"] == 4
        assert result["overall"]["mean"] == "99.3850"

    def test_precision_can_be_pinned(self):
        result = aggregate_entries([entry(88), entry(88), entry(87)], precision=6)
        assert result["overall"]["mean"] == "87.666667"

    def test_mixed_decimals_are_normalised_before_averaging(self):
        # 1 at 0dp is 1; 300 at 2dp is 3. The mean is 2, not 150.5.
        result = aggregate_entries([entry(1, 0), entry(300, 2)])
        assert result["overall"]["mean"] == "2.0000"
        assert result["overall"]["value_decimals_seen"] == [0, 2]

    def test_the_largest_legal_values_do_not_lose_digits(self):
        # |value| is capped at 1e38 on write. Sums are accumulated as Python
        # ints precisely so no Decimal context can quietly round them.
        big = 10**38
        result = aggregate_entries([entry(big), entry(big - 2)])
        # All 38 digits survive; the trailing ".00" is the declared precision,
        # not a loss. A Decimal accumulation at default context would have
        # rounded this to 28 significant digits.
        assert result["overall"]["mean"] == f"{big - 1}.00"
        assert result["overall"]["max"] == str(big)

    def test_eighteen_decimal_values_stay_readable(self):
        result = aggregate_entries([entry(1, 18), entry(3, 18)])
        assert result["overall"]["mean"] == "0.00000000000000000200"
        assert "E" not in result["overall"]["min"]

    def test_negative_values_average_correctly(self):
        result = aggregate_entries([entry(-88), entry(-87)])
        assert result["overall"]["mean"] == "-87.50"
        assert result["overall"]["min"] == "-88"


class TestSpread:
    def test_agreement_and_disagreement_are_distinguishable(self):
        # Both sets mean 90. Only the spread says one is a consensus and the
        # other is two camps -- which is the thing a single number cannot show.
        agreed = aggregate_entries([entry(90), entry(90), entry(90), entry(90)])
        split = aggregate_entries([entry(100), entry(100), entry(80), entry(80)])
        assert agreed["overall"]["mean"] == split["overall"]["mean"] == "90.00"
        assert agreed["overall"]["stdev"] == "0.00"
        assert split["overall"]["stdev"] == "10.00"

    def test_a_single_entry_has_no_spread(self):
        result = aggregate_entries([entry(90)])
        assert result["overall"]["stdev"] == "0.00"
        assert result["overall"]["count"] == 1

    def test_stdev_is_over_the_whole_set_not_a_sample(self):
        # Population, dividing by n: these entries are every entry, not a
        # sample drawn from a larger population. Sample stdev here would be
        # 2.16, not 1.87.
        result = aggregate_entries([entry(2), entry(4), entry(4), entry(6)])
        assert result["overall"]["stdev"] == "1.41"


# ---- tags carry the scale (§8.1) ----


class TestMixedTags:
    def test_no_overall_average_is_computed_across_tags(self):
        result = aggregate_entries(
            [entry(90, tag1="starred"), entry(250, tag1="responseTime")]
        )
        assert result["overall"] is None
        assert result["overall_withheld_reason"] == "mixed-tags"
        assert any("no meaning" in warning for warning in result["warnings"])

    def test_the_per_tag_breakdown_is_returned_anyway(self):
        # Withholding the meaningless number must not cost the caller the
        # meaningful ones.
        result = aggregate_entries(
            [
                entry(90, tag1="starred"),
                entry(80, tag1="starred"),
                entry(250, tag1="responseTime"),
            ]
        )
        assert result["by_tag"]["starred"]["mean"] == "85.00"
        assert result["by_tag"]["responseTime"]["mean"] == "250.00"
        assert result["distinct_tags"] == ["responseTime", "starred"]

    def test_opting_in_computes_it_and_says_so(self):
        result = aggregate_entries(
            [entry(90, tag1="starred"), entry(250, tag1="responseTime")],
            allow_mixed_tags=True,
        )
        assert result["overall"]["mean"] == "170.00"
        assert any("unrelated tag scales" in w for w in result["warnings"])

    def test_a_tag_filtered_set_gets_its_average(self):
        result = aggregate_entries([entry(90), entry(80)], tag1="starred")
        assert result["overall"]["mean"] == "85.00"
        assert result["overall_withheld_reason"] is None

    def test_untagged_entries_are_their_own_group(self):
        # An entry with no tag declares no scale at all, so mixing it with a
        # tagged one is the same hazard.
        result = aggregate_entries([entry(90, tag1=""), entry(80, tag1="starred")])
        assert result["overall"] is None
        assert set(result["by_tag"]) == {"", "starred"}

    def test_one_tag_needs_no_opt_in(self):
        result = aggregate_entries([entry(90), entry(80)])
        assert result["overall"]["mean"] == "85.00"
        assert result["warnings"] == []


# ---- what is counted ----


class TestSetSelection:
    def test_revoked_entries_are_excluded(self):
        result = aggregate_entries([entry(100), entry(0, revoked=True)])
        assert result["count"] == 1
        assert result["overall"]["mean"] == "100.00"

    def test_an_empty_set_yields_no_average(self):
        result = aggregate_entries([])
        assert result["overall"] is None
        assert result["overall_withheld_reason"] == "no-entries"
        assert result["on_chain_equivalent"]["average"] is None

    def test_distinct_reviewers_are_counted(self):
        result = aggregate_entries(
            [
                entry(90, client=CLIENT_A),
                entry(80, client=CLIENT_A),
                entry(70, client=CLIENT_B),
            ]
        )
        assert result["count"] == 3
        assert result["distinct_clients"] == 2

    def test_one_dominant_reviewer_is_flagged(self):
        # A mean over five entries where four came from one address is that
        # address's opinion, not a consensus -- and writing four is free.
        result = aggregate_entries(
            [entry(100, client=CLIENT_A, index=i) for i in range(1, 5)]
            + [entry(10, client=CLIENT_B)]
        )
        assert any("wrote 4 of 5 entries" in w for w in result["warnings"])

    def test_an_even_spread_is_not_flagged(self):
        result = aggregate_entries(
            [
                entry(90, client=CLIENT_A),
                entry(80, client=CLIENT_B),
                entry(70, client=CLIENT_C),
                entry(60, client=CLIENT_A, index=2),
            ]
        )
        assert result["warnings"] == []


# ---- agreeing with the chain (§8.4) ----


class TestOnChainComparison:
    @pytest.mark.parametrize(
        "values",
        [
            [88, 88, 87],
            [90, 85, 77, 100, 61],
            [1],
            [-88, -87],
            [100, 100, 100],
        ],
    )
    def test_the_chain_value_is_the_truncated_form_of_the_mean(self, values):
        # The two tools report different averages for the same agent by
        # design, and that difference must be pure truncation -- nothing else.
        # If they ever diverged for another reason, one of them would be wrong.
        entries = [entry(value) for value in values]
        result = aggregate_entries(entries, precision=18)

        chain = Decimal(result["on_chain_equivalent"]["summary_value"])
        mean = Decimal(result["overall"]["mean"])
        assert chain == mean.to_integral_value(rounding="ROUND_DOWN")

    def test_it_matches_what_the_contract_would_return(self, rep, toolkit):
        for index, value in enumerate([90, 85, 77, 100, 61]):
            rep.store.give(AGENT, [CLIENT_A, CLIENT_B, CLIENT_C][index % 3], value, 0, "s")
        clients = [CLIENT_A, CLIENT_B, CLIENT_C]

        expected = rep.store.get_summary(AGENT, clients, "s", "")
        result = aggregate_feedback(toolkit.client, AGENT, clients, tag1="s")
        chain = result["on_chain_equivalent"]
        assert (
            chain["summary_value"],
            chain["summary_value_decimals"],
        ) == expected[1:]

    def test_the_equivalent_is_computed_without_an_extra_call(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 88, 0, "starred")
        aggregate_feedback(toolkit.client, AGENT, [CLIENT_A], tag1="starred")
        # summarise_like_chain runs over entries already fetched, so the
        # comparison costs nothing beyond the readAllFeedback that was needed
        # anyway.
        assert rep.call_args("getSummary") == []
        assert len(rep.call_args("readAllFeedback")) == 1


# ---- the fetching wrapper ----


class TestAggregateFeedback:
    def test_reviewers_are_required(self, rep, toolkit):
        with pytest.raises(FeedbackQueryError):
            aggregate_feedback(toolkit.client, AGENT)
        assert rep.call_args("readAllFeedback") == []

    def test_it_aggregates_what_the_reviewers_wrote(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 88, 0, "starred")
        rep.store.give(AGENT, CLIENT_B, 88, 0, "starred")
        rep.store.give(AGENT, CLIENT_C, 87, 0, "starred")

        result = aggregate_feedback(
            toolkit.client, AGENT, [CLIENT_A, CLIENT_B, CLIENT_C], tag1="starred"
        )
        assert result["count"] == 3
        assert result["overall"]["mean"] == "87.67"
        assert result["filtered_by_client"] is True
        assert result["agent_id"] == AGENT

    def test_a_reviewer_outside_the_list_is_excluded(self, rep, toolkit):
        rep.store.give(AGENT, CLIENT_A, 100, 0, "starred")
        rep.store.give(AGENT, CLIENT_C, 0, 0, "starred")
        result = aggregate_feedback(toolkit.client, AGENT, [CLIENT_A], tag1="starred")
        assert result["overall"]["mean"] == "100.00"

    def test_wide_reviewer_lists_are_chunked(self, rep, toolkit):
        clients = [f"0x{index:040x}" for index in range(1, 61)]
        for address in clients:
            rep.store.give(AGENT, address, 50, 0, "starred")

        result = aggregate_feedback(
            toolkit.client,
            AGENT,
            clients,
            tag1="starred",
            config=ReputationConfig(chunk_size=25, max_clients=200),
        )
        assert result["rpc_calls"] == 3
        assert result["count"] == 60
        assert result["overall"]["mean"] == "50.00"

    def test_no_matching_feedback_is_not_a_rating_of_zero(self, rep, toolkit):
        result = aggregate_feedback(toolkit.client, AGENT, [CLIENT_A])
        assert result["overall"] is None
        assert any("absence of data" in warning for warning in result["warnings"])

    def test_the_allowlist_supplies_reviewers(self, rep, mock_web3):
        rep.store.give(AGENT, CLIENT_A, 90, 0, "starred")
        rep.store.give(AGENT, CLIENT_C, 10, 0, "starred")
        kit = ERC8004Toolkit(rpc_url="http://fake-rpc", client_allowlist=[CLIENT_A])

        result = aggregate_feedback(kit.client, AGENT, config=kit.reputation_cfg)
        assert result["count"] == 1
        assert any("client_allowlist" in warning for warning in result["warnings"])

    def test_live_mixed_tags_withhold_the_average(self, rep, toolkit):
        # The shape Base agent 100 actually has: several reviewers, several
        # unrelated tags, no filter.
        rep.store.give(AGENT, CLIENT_A, 5, 0, "unreliable")
        rep.store.give(AGENT, CLIENT_B, 71, 0, "trust-score")
        rep.store.give(AGENT, CLIENT_C, 250, 0, "responseTime")

        result = aggregate_feedback(toolkit.client, AGENT, [CLIENT_A, CLIENT_B, CLIENT_C])
        assert result["overall"] is None
        assert result["overall_withheld_reason"] == "mixed-tags"
        assert len(result["by_tag"]) == 3
        # The registry would happily average them regardless.
        assert result["on_chain_equivalent"]["summary_value"] == 108


# ---- the toolkit surface ----


class TestTool:
    def test_it_is_registered(self, tools):
        assert "aggregate_feedback" in tools

    def test_it_works_through_the_tool(self, rep, tools):
        rep.store.give(AGENT, CLIENT_A, 876, 1, "starred")
        rep.store.give(AGENT, CLIENT_B, 874, 1, "starred")

        result = tools["aggregate_feedback"].invoke(
            {"agent": str(AGENT), "clients": [CLIENT_A, CLIENT_B], "tag1": "starred"}
        )
        assert result["overall"]["mean"] == "87.500"
        assert result["on_chain_equivalent"]["average"] == "87.5"

    def test_missing_reviewers_reach_the_model_readably(self, rep, tools):
        with pytest.raises(ToolException) as err:
            tools["aggregate_feedback"].invoke({"agent": str(AGENT)})
        assert "get_feedback_clients" in str(err.value)

    def test_every_number_is_a_string_not_a_float(self, rep, tools):
        # Binary floats cannot hold these fixed-point values, so none of them
        # is allowed to become one on the way out.
        rep.store.give(AGENT, CLIENT_A, 876, 1, "starred")
        result = tools["aggregate_feedback"].invoke(
            {"agent": str(AGENT), "clients": [CLIENT_A]}
        )
        stats = result["overall"]
        for key in ("mean", "median", "min", "max", "stdev"):
            assert isinstance(stats[key], str), key
            assert not isinstance(stats[key], float)


def test_to_decimal_underpins_all_of_it():
    # Every value above traces back through here; if this were float-based the
    # exactness claimed by the rest of the module would be fiction.
    assert to_decimal(876, 1) == Decimal("87.6")
    assert summarise_like_chain([entry(876, 1), entry(874, 1)]) == (2, 875, 1)
