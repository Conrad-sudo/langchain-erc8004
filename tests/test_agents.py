"""
Agent reference parsing (agents.py).

The mismatch cases matter more than the happy path. Agent 412 on Base and
agent 412 on Optimism are unrelated parties sharing a number, so a reference
that names the wrong chain must fail loudly -- silently reading the local one
is precisely how an agent is talked into trusting a stranger.
"""

import pytest

from langchain_erc8004.agents import (
    AgentRefError,
    format_agent_ref,
    format_registry_ref,
    parse_agent_ref,
)
from langchain_erc8004.networks import IDENTITY_MAINNET

BASE = 8453
BOUND = {"chain_id": BASE, "identity_registry": IDENTITY_MAINNET}
QUALIFIED = f"eip155:{BASE}:{IDENTITY_MAINNET}:412"
REGISTRY_ONLY = f"eip155:{BASE}:{IDENTITY_MAINNET}"


class TestAcceptedForms:
    def test_bare_int(self):
        assert parse_agent_ref(412, **BOUND).agent_id == 412

    def test_numeric_string(self):
        assert parse_agent_ref("412", **BOUND).agent_id == 412

    def test_fully_qualified(self):
        ref = parse_agent_ref(QUALIFIED, **BOUND)
        assert (ref.agent_id, ref.chain_id, ref.registry) == (412, BASE, IDENTITY_MAINNET)

    def test_registry_reference_plus_separate_id(self):
        assert parse_agent_ref(REGISTRY_ONLY, agent_id=412, **BOUND).agent_id == 412

    def test_registry_address_is_case_insensitive(self):
        # Callers paste addresses from explorers in every casing there is.
        ref = f"eip155:{BASE}:{IDENTITY_MAINNET.lower()}:412"
        assert parse_agent_ref(ref, **BOUND).agent_id == 412

    def test_namespace_is_case_insensitive(self):
        assert (
            parse_agent_ref(f"EIP155:{BASE}:{IDENTITY_MAINNET}:412", **BOUND).agent_id == 412
        )


class TestRejectedReferences:
    def test_wrong_chain_is_refused_not_redirected(self):
        ref = f"eip155:10:{IDENTITY_MAINNET}:412"
        with pytest.raises(AgentRefError, match="names chain 10"):
            parse_agent_ref(ref, **BOUND)

    def test_wrong_registry_is_refused(self):
        ref = f"eip155:{BASE}:{'0x' + 'ab' * 20}:412"
        with pytest.raises(AgentRefError, match="different registries"):
            parse_agent_ref(ref, **BOUND)

    def test_unsupported_namespace(self):
        with pytest.raises(AgentRefError, match="Unsupported namespace"):
            parse_agent_ref(f"solana:{BASE}:{IDENTITY_MAINNET}:412", **BOUND)

    def test_registry_reference_without_an_id(self):
        with pytest.raises(AgentRefError, match="names a registry but no agent"):
            parse_agent_ref(REGISTRY_ONLY, **BOUND)

    def test_conflicting_ids_are_refused(self):
        # Two different answers to "which agent" is never a safe guess.
        with pytest.raises(AgentRefError, match="Pass one or the other"):
            parse_agent_ref(QUALIFIED, agent_id=999, **BOUND)

    def test_matching_duplicate_id_is_allowed(self):
        assert parse_agent_ref(QUALIFIED, agent_id=412, **BOUND).agent_id == 412

    @pytest.mark.parametrize("bad", ["", "abc", "4.5", "-1", "0x1f"])
    def test_non_numeric_ids(self, bad):
        with pytest.raises(AgentRefError):
            parse_agent_ref(bad, **BOUND)

    def test_zero_is_a_real_agent(self):
        """`agentId = $._lastId++` is a post-increment, so the first id is 0.

        This package rejected agent 0 until 2026-08-19, on the belief that ids
        started at 1. Verified live that day: agent 0 is registered on Base
        mainnet (owner 0xa1DaEe3E…, a data: URI) and on Sepolia (owner
        0xA7132182…, an ipfs:// URI). Rejecting it refused a real agent.

        Do not confuse this with feedbackIndex, which genuinely is 1-based --
        the reputation registry uses `++$._lastIndex`, a pre-increment.
        """
        assert parse_agent_ref(0, **BOUND).agent_id == 0

    def test_negative_ids_are_refused(self):
        with pytest.raises(AgentRefError, match="must not be negative"):
            parse_agent_ref(-1, **BOUND)

    def test_booleans_are_not_ids(self):
        with pytest.raises(AgentRefError):
            parse_agent_ref(True, **BOUND)

    def test_malformed_shapes(self):
        with pytest.raises(AgentRefError, match="Malformed agent reference"):
            parse_agent_ref("eip155:8453", **BOUND)


class TestFormatting:
    def test_registry_ref_matches_the_spec_shape(self):
        # This exact string is what a registration file must carry for the
        # §7.4 join verification to match.
        assert format_registry_ref(BASE, IDENTITY_MAINNET) == f"eip155:8453:{IDENTITY_MAINNET}"

    def test_agent_ref_round_trips(self):
        formatted = format_agent_ref(412, BASE, IDENTITY_MAINNET)
        assert parse_agent_ref(formatted, **BOUND).agent_id == 412

    def test_str_of_a_ref_is_the_qualified_form(self):
        assert str(parse_agent_ref(412, **BOUND)) == QUALIFIED
