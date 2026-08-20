"""
Reads against real chains: Base mainnet and Ethereum Sepolia.

These exist because the mocked suite can only check the package against my
understanding of the registries, and that understanding has been wrong three
times. Every assertion below that looks oddly specific is guarding a bug live
probing already found:

  * agent **0** exists -- ids come from `$._lastId++`, a post-increment, and
    this package rejected 0 outright until 2026-08-19;
  * `getSummary` and `aggregate_feedback` differ only by truncation, on real
    feedback with real mixed tags;
  * a wide client list still answers, because it gets chunked.

Nothing here writes. See test_live_writes.py for that.
"""

import pytest

from langchain_erc8004.aggregate import aggregate_feedback
from langchain_erc8004.registries import identity, reputation
from langchain_erc8004.registries.reputation import ReputationConfig, summarise_like_chain

# Registered by the M10 write suite on 2026-08-19 and then transferred away, so
# it is stable: a data: registration file that names it back, and an agentWallet
# the transfer cleared. Both facts are asserted below.
PROBE_AGENT = 9686


class TestRegistryHandshake:
    def test_both_registries_answer_and_are_paired(self, base):
        info = base.registry_info()
        assert info["identity_registry"]["version"].startswith("2.")
        assert info["reputation_registry"]["version"].startswith("2.")
        # The reputation registry stores the identity registry it trusts. If
        # these disagree, feedback read here describes different agents.
        assert info["registries_paired"] is True

    def test_the_vanity_addresses_really_are_shared(self, base, sepolia):
        # The whole networks.py design rests on this: one address pair per
        # class, every chain. If it stopped holding, a per-chain table would
        # be needed and every unlisted chain would break.
        assert base.client.identity_registry != sepolia.client.identity_registry
        assert base.client.identity_registry.startswith("0x8004")
        assert sepolia.client.identity_registry.startswith("0x8004")


class TestIdentityReads:
    def test_agent_zero_exists(self, base, sepolia):
        """`agentId = $._lastId++` is a post-increment, so the first id is 0.

        This package raised "must be a positive agent id" for agent 0 until
        2026-08-19, refusing to read a real agent on every chain at once.
        """
        for toolkit in (base, sepolia):
            result = identity.agent_exists(toolkit.client, 0)
            assert result["exists"] is True, toolkit.client.chain_name
            assert result["owner"]

    def test_a_missing_agent_reads_as_absent_not_as_an_error(self, base):
        result = identity.agent_exists(base.client, 999_999_999)
        assert result["exists"] is False
        assert result["owner"] is None

    def test_a_missing_agent_names_itself_in_the_error(self, base):
        from langchain_erc8004.client import AgentNotFound

        with pytest.raises(AgentNotFound, match="999999999"):
            identity.get_agent_owner(base.client, 999_999_999)

    def test_the_registration_join_verifies_end_to_end(self, sepolia):
        """§7.4 against a real agent whose file really does claim it back.

        The package's headline claim. PROBE_AGENT carries a data: URI listing
        `eip155:11155111:<registry>:9686` under `registrations`, so this
        exercises resolve -> parse -> match without depending on a gateway.
        """
        result = identity.get_agent(sepolia.client, PROBE_AGENT, resolution=sepolia.resolution)
        assert result["registration_verified"] is True
        assert result["verification_reason"] == "verified"
        assert result["summary"]["name"]
        # Content from that file is somebody's self-description, and the tool
        # has to say so wherever it is returned.
        assert "UNTRUSTED" in result["untrusted_content"]

    def test_a_transfer_cleared_the_agent_wallet(self, sepolia):
        """Confirmed by broadcasting on 2026-08-19, not read from source.

        The registry overrides ERC-721 `_update` to blank agentWallet on any
        non-mint transfer, so a wallet the old owner proved control of cannot
        carry over. PROBE_AGENT had a wallet bound, was transferred, and came
        out with none. An earlier version of this package told users the
        opposite.
        """
        wallet = identity.get_agent_wallet(sepolia.client, PROBE_AGENT)
        assert wallet["is_set"] is False
        # Never the zero address: that is a fact about storage, not an address
        # to hand a model.
        assert wallet["agent_wallet"] is None

    def test_uri_schemes_in_the_wild(self, base):
        # Live agents store https, ipfs, data -- and sometimes raw JSON with no
        # scheme at all, which must not be reported as a fetchable URI.
        schemes = set()
        for agent_id in (0, 1, 100, 1000):
            info = identity.get_agent_uri(base.client, agent_id)
            schemes.add(info["scheme"])
            assert info["has_uri"] == bool(info["agent_uri"])
        assert schemes, "no agent returned a URI at all"


class TestReputationReads:
    def test_popular_agents_have_several_reviewers(self, base):
        # The premise of the whole sybil-filtering design: real agents have
        # multiple distinct reviewers, so filtering is a meaningful choice.
        for agent_id in (1, 100, 1000):
            result = reputation.get_feedback_clients(base.client, agent_id)
            assert result["total_count"] >= 2, agent_id
            assert len(set(result["clients"])) == len(result["clients"])

    def test_every_entry_is_attributed(self, base):
        clients = reputation.get_feedback_clients(base.client, 1)["clients"]
        result = reputation.get_agent_feedback(base.client, 1, clients[:5])
        assert result["count"] > 0
        assert all(entry["client"] for entry in result["feedback"])
        assert result["filtered_by_client"] is True

    def test_real_agents_mix_tags(self, base):
        # Agent 1 carried sixteen distinct tag1 values on 2026-08-19. This is
        # why aggregate_feedback withholds an overall average by default.
        clients = reputation.get_feedback_clients(base.client, 1)["clients"]
        result = reputation.get_agent_feedback(base.client, 1, clients)
        assert len(result["distinct_tags"]) > 1
        assert any("not comparable" in warning for warning in result["warnings"])

    def test_a_wide_client_list_is_chunked_and_still_answers(self, base):
        """§11.8: these views are unbounded loops inside a gas-metered call.

        Chunking is what keeps a popular agent readable. The assertion that
        matters is not that it chunked, but that the chunked result equals the
        unchunked one -- a merge that silently dropped a batch would look fine.
        """
        clients = reputation.get_feedback_clients(base.client, 1)["clients"]
        if len(clients) < 6:
            pytest.skip("agent 1 no longer has enough reviewers to chunk")

        chunked = reputation.get_agent_feedback(
            base.client, 1, clients, config=ReputationConfig(chunk_size=5)
        )
        whole = reputation.get_agent_feedback(
            base.client, 1, clients, config=ReputationConfig(chunk_size=1000)
        )
        assert chunked["rpc_calls"] > whole["rpc_calls"] == 1
        assert chunked["feedback"] == whole["feedback"]

    def test_too_many_reviewers_fails_before_the_call(self, base):
        from langchain_erc8004.registries.reputation import FeedbackQueryError

        with pytest.raises(FeedbackQueryError, match="max_clients"):
            reputation.get_agent_feedback(
                base.client,
                1,
                [f"0x{index:040x}" for index in range(1, 30)],
                config=ReputationConfig(max_clients=10),
            )


class TestAggregationAgainstTheChain:
    def test_the_local_summary_reproduces_getsummary_exactly(self, base):
        """§8.4: the two must differ only by truncation, on real data.

        `getSummary` is called for real here and compared against the same
        arithmetic replayed locally over `readAllFeedback` entries. They have
        to agree exactly -- that equality is what lets get_feedback_summary
        chunk a wide client list without changing its answer.
        """
        clients = reputation.get_feedback_clients(base.client, 1)["clients"]
        on_chain = base.client.reputation.functions.getSummary(1, clients, "", "").call()
        entries = reputation.get_agent_feedback(base.client, 1, clients)["feedback"]
        assert summarise_like_chain(entries) == tuple(on_chain)

    def test_aggregation_keeps_the_fraction_the_chain_throws_away(self, base):
        # The reason aggregate.py exists. Truncating our exact mean must land
        # on the registry's integer answer.
        from decimal import Decimal

        clients = reputation.get_feedback_clients(base.client, 100)["clients"]
        result = aggregate_feedback(
            base.client, 100, clients, allow_mixed_tags=True, precision=18
        )
        if not result["count"]:
            pytest.skip("agent 100 has no feedback from these reviewers any more")

        chain = Decimal(result["on_chain_equivalent"]["summary_value"])
        mean = Decimal(result["overall"]["mean"])
        assert chain == mean.to_integral_value(rounding="ROUND_DOWN")

    def test_mixed_tags_withhold_the_overall_average(self, base):
        clients = reputation.get_feedback_clients(base.client, 1)["clients"]
        result = aggregate_feedback(base.client, 1, clients)
        assert result["overall"] is None
        assert result["overall_withheld_reason"] == "mixed-tags"
        # Withholding the meaningless number must not cost the useful ones.
        assert len(result["by_tag"]) > 1


class TestPreflight:
    def test_a_contract_that_cannot_hold_an_nft_is_refused_in_calls_mode(self, sepolia):
        """§11 / P3: the guarantee has to hold for smart accounts too.

        "A plan certain to revert is never built" came from the gas estimate,
        which calls mode does not make -- so a register from an account that
        cannot answer onERC721Received built cleanly and reverted on-chain with
        the fee spent. The sender here is the reputation registry: a real
        deployed contract that certainly implements no ERC-721 receiver, and
        eth_call proves it without spending anything.
        """
        from langchain_core.tools import ToolException

        contract = sepolia.client.reputation_registry
        assert sepolia.client.w3.eth.get_code(contract), "expected a deployed contract"
        with pytest.raises(ToolException) as caught:
            identity.register_agent(sepolia.client, from_address=contract, tx_mode="calls")
        message = str(caught.value)
        # Named, not quoted as four bytes from a contract nobody has heard of.
        assert "ERC721InvalidReceiver(address)" in message
        assert "Register a new agent" in message

    def test_the_same_sender_is_warned_in_words_as_well(self, sepolia):
        # The simulation says "it reverts"; only the warning says why, and a
        # counterfactual account has no code to simulate against at all.
        from langchain_erc8004.plans import GasConfig

        plan = identity.register_agent(
            sepolia.client,
            from_address=sepolia.client.reputation_registry,
            tx_mode="calls",
            gas_cfg=GasConfig(estimate_gas=False),
        )
        assert any("onERC721Received" in w for w in plan["summary"]["warnings"])

    def test_an_address_with_no_isvalidsignature_answers_nothing(self, sepolia):
        """Three-state, against a live contract rather than a mock.

        A wallet that rejects and a wallet that cannot be asked are different
        facts: the first is a certain revert, the second is unknowable from
        here. Conflating them would lock out every wallet that reverts on a
        bad signature instead of returning a value.
        """
        from langchain_erc8004.typed_data import erc1271_accepts

        verdict = erc1271_accepts(
            sepolia.client, sepolia.client.reputation_registry, b"\x11" * 32, b"\x22" * 65
        )
        assert verdict is None


class TestResolution:
    def test_a_data_uri_resolves_without_the_network(self, sepolia):
        from langchain_erc8004.resolution import resolve_uri

        info = identity.get_agent_uri(sepolia.client, PROBE_AGENT)
        assert info["scheme"] == "data"
        resolved = resolve_uri(info["agent_uri"], sepolia.resolution)
        assert resolved.ok
        assert resolved.source == "data:"
        # A data: URI carries its own bytes, so there is no separate content
        # hash to check them against -- three-state, not False.
        assert resolved.content_verified is None

    def test_a_uri_that_declares_base64_and_carries_json_says_which_bug_it_is(self, sepolia):
        """Sepolia agent 100 publishes `data:application/json;base64,{"type"…`.

        Refusing is right -- the header is the only statement of how the bytes
        are encoded. But this used to report "Incorrect padding", which
        describes a symptom of the *agent's* bug in terms the reader can
        neither recognise nor act on.
        """
        from langchain_erc8004.resolution import resolve_uri

        uri = identity.get_agent_uri(sepolia.client, 100)["agent_uri"] or ""
        if not (uri.startswith("data:") and ";base64," in uri.split(",")[0] + ","):
            pytest.skip("Sepolia agent 100 no longer publishes a base64 data: URI")
        payload = uri.partition(",")[2]
        if payload.lstrip()[:1] not in ("{", "["):
            pytest.skip("Sepolia agent 100's payload is now correctly encoded")

        resolved = resolve_uri(uri, sepolia.resolution)
        assert resolved.ok is False
        error = resolved.error or ""
        assert "declares ;base64 but its payload is plain JSON" in error
        assert "padding" not in error.lower()

    def test_a_direct_https_failure_does_not_blame_a_gateway(self, sepolia):
        """_http_get serves the ipfs path and the https path, and only one of
        them involves a gateway.

        Sepolia agent 500 publishes an https:// URL that 404s. Reporting that
        as "Gateway returned HTTP 404" points the reader at their own gateway
        list, which had nothing to do with it.
        """
        from langchain_erc8004.resolution import resolve_uri

        uri = identity.get_agent_uri(sepolia.client, 500)["agent_uri"] or ""
        if not uri.startswith("https://"):
            pytest.skip("Sepolia agent 500 no longer publishes over https")

        resolved = resolve_uri(uri, sepolia.resolution)
        if resolved.ok:
            pytest.skip("that URL resolves now, so there is no failure to word")
        error = resolved.error or ""
        assert "Gateway" not in error
        assert "Server returned HTTP" in error or "Request failed" in error

    def test_an_unreachable_gateway_fails_cleanly_and_bounded(self, sepolia):
        """ipfs:// against gateways this host cannot reach.

        Not a skip: "the network is blocked" is a real deployment, and what
        matters is that it degrades into a readable error inside the timeout
        budget rather than hanging an agent loop. Where egress *is* available
        this asserts the happy path instead.
        """
        import time

        from langchain_erc8004.resolution import resolve_uri

        uri = identity.get_agent_uri(sepolia.client, 1)["agent_uri"]
        if not uri.startswith("ipfs://"):
            pytest.skip("Sepolia agent 1 no longer publishes over ipfs")

        started = time.monotonic()
        resolved = resolve_uri(uri, sepolia.resolution)
        elapsed = time.monotonic() - started
        assert elapsed < sepolia.resolution.total_budget

        if resolved.ok:
            assert isinstance(resolved.document, dict)
            # CIDv0 (`Qm…`) is dag-pb, so its hash covers a UnixFS wrapper this
            # package does not parse -- unverifiable, which is not the same as
            # unverified.
            assert resolved.content_verified is None
        else:
            error = resolved.error or ""
            assert "gateway" in error.lower()
            # Every gateway tried has to be named, or a partial outage is
            # indistinguishable from a total one.
            for gateway in sepolia.resolution.ipfs_gateways:
                host = gateway.split("/")[2]
                assert host in error, f"{host} missing from the error"
