"""
The Validation Registry: opt-in, and the trap-heavy one.

Nothing is deployed anywhere, so this module can only be exercised against a
caller-supplied address. That shapes the tests: the first thing checked is that
it stays switched off and says why, and the rest run against a mock standing in
for somebody's own deployment.

Four behaviours carry the weight, all of them cases where this registry differs
from the reputation one in a way that would bite a reader who assumed they
matched:

  * `getSummary` here has **no** guard on an empty validator list, so the
    package supplies the discipline the contract omits;
  * `requestHash` is a caller-chosen primary key, not a content hash;
  * a response of 0 is stored identically to no response at all;
  * the registry checks ownership against *its own* identity registry, which a
    caller-supplied deployment need not share with the toolkit.
"""

import pytest
from langchain_core.tools import ToolException
from web3 import Web3

from langchain_erc8004.abis import IDENTITY_REGISTRY_ABI
from langchain_erc8004.client import RegistryNotConfigured
from langchain_erc8004.registries import validation
from langchain_erc8004.registries.identity import NotAuthorized
from langchain_erc8004.registries.validation import (
    MAX_RESPONSE,
    ValidationError,
    ValidationNotFound,
    derive_request_hash,
)
from langchain_erc8004.toolkit import ERC8004Toolkit
from tests.web3_mocks import (
    AGENT_OWNER,
    CLIENT_A,
    IDENTITY_MAINNET,
    VALIDATION_ADDRESS,
    IdentityEnv,
)

AGENT = 412
OWNER = Web3.to_checksum_address(AGENT_OWNER)
VALIDATOR = Web3.to_checksum_address(CLIENT_A)
URI = "ipfs://bafkreirequest"
REQUEST = "0x" + "ab" * 32


class Status:
    """The 6-tuple getValidationStatus returns, built for readability."""

    def __init__(
        self,
        validator=VALIDATOR,
        agent_id=AGENT,
        response=0,
        tag="",
        response_hash=b"\x00" * 32,
        last_update=1_760_000_000,
    ):
        self.tuple = (validator, agent_id, response, response_hash, tag, last_update)


@pytest.fixture
def ident(mock_web3):
    env = IdentityEnv(mock_web3)
    env.set_authorized(True)
    env.set_owner(OWNER)
    return env


@pytest.fixture
def vreg(mock_web3, ident):
    """A toolkit with a caller-supplied validation registry, plus its mock."""
    toolkit = ERC8004Toolkit(
        rpc_url="http://fake-rpc",
        validation_registry=VALIDATION_ADDRESS,
        tx_mode="calls",
        from_address=OWNER,
    )
    contract = mock_web3.validation()
    # Paired to the same identity registry the toolkit reads agents from --
    # the sane default; a mismatch is exercised separately.
    contract.functions.getIdentityRegistry.return_value.call.return_value = IDENTITY_MAINNET
    contract.functions.getValidationStatus.return_value.call.side_effect = lambda: (
        _ for _ in ()
    ).throw(_unknown())
    return toolkit, contract


@pytest.fixture
def vtools(vreg):
    toolkit, _ = vreg
    return {t.name: t for t in toolkit.get_tools()}


def _unknown():
    from web3.exceptions import ContractLogicError

    return ContractLogicError("execution reverted: unknown")


def set_status(contract, status: Status | None):
    """What getValidationStatus answers; None means the request does not exist."""
    call = contract.functions.getValidationStatus.return_value.call
    if status is None:
        call.side_effect = lambda *a, **k: (_ for _ in ()).throw(_unknown())
    else:
        call.side_effect = None
        call.return_value = status.tuple


# ---- staying switched off ----


class TestOptIn:
    def test_no_validation_tools_without_an_address(self, toolkit):
        names = {t.name for t in toolkit.get_tools()}
        assert not any("validation" in name for name in names)

    def test_the_tools_appear_once_configured(self, vtools):
        assert {
            "get_validation_status",
            "get_agent_validations",
            "get_validator_requests",
            "get_validation_summary",
            "list_all_validations",
            "request_validation",
            "submit_validation_response",
        } <= set(vtools)

    def test_the_core_explains_why_it_is_off(self, toolkit):
        """§9: the reason has to be legible, not just an absence.

        "There is no canonical deployment" is a fact about ERC-8004, not a
        misconfiguration, and a caller who does not know it will assume the
        package is broken.
        """
        with pytest.raises(RegistryNotConfigured) as err:
            toolkit.client.validation  # noqa: B018
        assert "no canonical deployment" in str(err.value)
        assert "validation_registry=" in str(err.value)


# ---- reading a request ----


class TestValidationStatus:
    def test_an_answered_request_reads_back(self, vreg):
        toolkit, contract = vreg
        set_status(contract, Status(response=95, tag="code-audit"))
        result = validation.get_validation_status(toolkit.client, REQUEST)
        assert result["response"] == 95
        assert result["has_response"] is True
        assert result["tag"] == "code-audit"
        assert result["validator"] == VALIDATOR

    def test_a_pending_request_is_not_reported_as_a_verdict_of_zero(self, vreg):
        """The trap. A fresh request stores response 0, tag "", hash 0 -- and
        so does a validator who deliberately scored the agent 0.

        `getValidationStatus` does not return the `hasResponse` flag that would
        separate them, so this reports null rather than picking one. Calling it
        `false` would be a claim; calling it a 0 verdict would be worse.
        """
        toolkit, contract = vreg
        set_status(contract, Status(response=0))
        result = validation.get_validation_status(toolkit.client, REQUEST)
        assert result["response"] == 0
        assert result["has_response"] is None
        assert any("indistinguishable" in w for w in result["warnings"])

    @pytest.mark.parametrize(
        ("kwargs", "why"),
        [
            ({"response": 1}, "a nonzero score"),
            ({"tag": "audit"}, "a tag only a responder sets"),
            ({"response_hash": b"\x11" * 32}, "a response document"),
        ],
    )
    def test_any_trace_of_an_answer_resolves_the_ambiguity(self, vreg, kwargs, why):
        toolkit, contract = vreg
        set_status(contract, Status(**kwargs))
        assert (
            validation.get_validation_status(toolkit.client, REQUEST)["has_response"] is True
        ), why

    def test_an_unknown_hash_says_where_to_find_a_real_one(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        with pytest.raises(ValidationNotFound, match="get_agent_validations"):
            validation.get_validation_status(toolkit.client, REQUEST)

    @pytest.mark.parametrize("bad", ["0xdead", "not-hex", "0x" + "ab" * 33])
    def test_a_malformed_hash_is_refused(self, vreg, bad):
        toolkit, _ = vreg
        with pytest.raises(ValidationError, match="32 bytes"):
            validation.get_validation_status(toolkit.client, bad)


class TestListings:
    def test_agent_validations_are_requests_not_results(self, vreg):
        toolkit, contract = vreg
        contract.functions.getAgentValidations.return_value.call.return_value = [
            b"\x11" * 32,
            b"\x22" * 32,
        ]
        result = validation.get_agent_validations(toolkit.client, AGENT)
        assert result["count"] == 2
        assert result["request_hashes"][0] == "0x" + "11" * 32
        # A long list means somebody asked often; the agent's own side chooses
        # who gets asked.
        assert any("not results" in w for w in result["warnings"])

    def test_validator_requests_are_listed(self, vreg):
        toolkit, contract = vreg
        contract.functions.getValidatorRequests.return_value.call.return_value = [b"\x33" * 32]
        result = validation.get_validator_requests(toolkit.client, VALIDATOR)
        assert result["validator"] == VALIDATOR
        assert result["count"] == 1


# ---- the summary, and the guard the contract does not have ----


class TestSummary:
    def _summary(self, contract, count, average):
        contract.functions.getSummary.return_value.call.return_value = (count, average)

    def test_validators_are_required(self, vreg):
        """The reputation registry reverts on an empty client list. This one
        does not -- it silently averages everyone.

        So the discipline has to come from here, and the message has to teach
        the next move rather than just refusing.
        """
        toolkit, contract = vreg
        with pytest.raises(ValidationError) as err:
            validation.get_validation_summary(toolkit.client, AGENT, [])
        assert "get_agent_validations" in str(err.value)
        assert "list_all_validations" in str(err.value)
        contract.functions.getSummary.assert_not_called()

    def test_a_named_validator_set_summarises(self, vreg):
        toolkit, contract = vreg
        self._summary(contract, 3, 88)
        result = validation.get_validation_summary(
            toolkit.client, AGENT, [VALIDATOR], tag="code-audit"
        )
        assert result["count"] == 3
        assert result["average_response"] == 88
        assert result["filtered_by_validator"] is True
        assert result["scale"] == "0-100"

    def test_no_answers_is_not_a_verdict_of_zero(self, vreg):
        # getSummary returns (0, 0) for both "nobody answered" and, in effect,
        # "everybody answered 0" -- so the count is what carries the meaning.
        toolkit, contract = vreg
        self._summary(contract, 0, 0)
        result = validation.get_validation_summary(toolkit.client, AGENT, [VALIDATOR])
        assert result["average_response"] is None
        assert any("absence of verdicts" in w for w in result["warnings"])

    def test_duplicate_validators_are_removed(self, vreg):
        toolkit, contract = vreg
        self._summary(contract, 1, 50)
        result = validation.get_validation_summary(
            toolkit.client, AGENT, [VALIDATOR, VALIDATOR]
        )
        assert result["validators_queried"] == [VALIDATOR]
        assert any("duplicate" in w for w in result["warnings"])

    def test_too_many_validators_fails_before_the_call(self, vreg):
        toolkit, contract = vreg
        with pytest.raises(ValidationError, match="max_validators"):
            validation.get_validation_summary(
                toolkit.client,
                AGENT,
                [f"0x{i:040x}" for i in range(1, 12)],
                max_validators=10,
            )
        contract.functions.getSummary.assert_not_called()

    def test_the_unfiltered_path_admits_what_it_is(self, vreg):
        toolkit, contract = vreg
        self._summary(contract, 9, 99)
        result = validation.list_all_validations(toolkit.client, AGENT)
        assert result["filtered_by_validator"] is False
        assert result["validators_queried"] is None
        joined = " ".join(result["warnings"])
        assert "unfiltered" in joined
        assert "chose which validators were asked" in joined


# ---- pairing ----


class TestPairing:
    def test_a_registry_bound_elsewhere_is_flagged(self, vreg, mock_web3):
        """A caller-supplied deployment can point at any identity registry.

        If it does, agent 412 in a request is that registry's agent 412 --
        a different party entirely -- and ownership is checked there too.
        """
        toolkit, contract = vreg
        other = "0x" + "99" * 20
        contract.functions.getIdentityRegistry.return_value.call.return_value = other
        contract.functions.getAgentValidations.return_value.call.return_value = []

        result = validation.get_agent_validations(toolkit.client, AGENT)
        joined = " ".join(result["warnings"])
        assert "bound to identity registry" in joined
        assert "different parties" in joined

    def test_an_unreadable_pairing_is_reported_not_assumed(self, vreg):
        toolkit, contract = vreg
        contract.functions.getIdentityRegistry.return_value.call.side_effect = ValueError(
            "no such function"
        )
        contract.functions.getAgentValidations.return_value.call.return_value = []
        result = validation.get_agent_validations(toolkit.client, AGENT)
        assert any("Could not read getIdentityRegistry" in w for w in result["warnings"])


# ---- requesting ----


class TestRequestValidation:
    def test_it_encodes_a_request(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        plan = validation.request_validation(
            toolkit.client, AGENT, VALIDATOR, URI, from_address=OWNER
        )
        summary = plan["summary"]
        assert summary["validator"] == VALIDATOR
        assert summary["request_uri"] == URI
        assert summary["request_hash"].startswith("0x")
        assert plan["calls"][0]["gas_key"] == "validation_request"

    def test_the_derived_hash_is_reproducible_and_specific(self):
        # Same three inputs, same key -- so asking twice is caught as a
        # duplicate rather than becoming a second request nobody tracks.
        first = derive_request_hash(AGENT, VALIDATOR, URI)
        assert first == derive_request_hash(AGENT, VALIDATOR, URI)
        assert first != derive_request_hash(AGENT + 1, VALIDATOR, URI)
        assert first != derive_request_hash(AGENT, OWNER, URI)
        assert first != derive_request_hash(AGENT, VALIDATOR, URI + "x")

    def test_a_hash_already_in_use_is_refused(self, vreg):
        """The contract rejects it with "exists" and keeps the first request.

        Worth catching here because the failure is not a hash mismatch -- it is
        somebody else's request silently keeping the key, and this one never
        existing.
        """
        toolkit, contract = vreg
        set_status(contract, Status(agent_id=999, response=50))
        with pytest.raises(ValidationError) as err:
            validation.request_validation(
                toolkit.client,
                AGENT,
                VALIDATOR,
                URI,
                request_hash=REQUEST,
                from_address=OWNER,
            )
        assert "primary key" in str(err.value)
        assert "999" in str(err.value)

    def test_the_zero_validator_is_refused(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        with pytest.raises(ValidationError, match="bad validator"):
            validation.request_validation(
                toolkit.client, AGENT, "0x" + "00" * 20, URI, from_address=OWNER
            )

    def test_an_empty_uri_is_refused(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        with pytest.raises(ValidationError, match="cannot be empty"):
            validation.request_validation(
                toolkit.client, AGENT, VALIDATOR, "  ", from_address=OWNER
            )

    def test_only_the_agents_side_may_ask(self, vreg, ident):
        toolkit, contract = vreg
        set_status(contract, None)
        ident.set_authorized(False)
        with pytest.raises(NotAuthorized, match="request validation"):
            validation.request_validation(
                toolkit.client, AGENT, VALIDATOR, URI, from_address=OWNER
            )

    def test_the_request_hash_is_called_out_as_the_only_handle(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        plan = validation.request_validation(
            toolkit.client, AGENT, VALIDATOR, URI, from_address=OWNER
        )
        warnings = " ".join(plan["summary"]["warnings"])
        assert "only handle" in warnings
        # And that naming a validator proves nothing about it.
        assert "does not make it a validator anybody else trusts" in warnings

    def test_ownership_is_checked_against_the_registrys_own_identity_registry(
        self, vreg, mock_web3
    ):
        """Not the toolkit's. The contract calls its own `_identityRegistry`,
        so preflighting against ours would answer a different question.
        """
        toolkit, contract = vreg
        set_status(contract, None)
        other = Web3.to_checksum_address("0x" + "99" * 20)
        contract.functions.getIdentityRegistry.return_value.call.return_value = other

        elsewhere = mock_web3.contract_for(other, IDENTITY_REGISTRY_ABI)
        elsewhere.functions.isAuthorizedOrOwner.return_value.call.return_value = False
        with pytest.raises(NotAuthorized):
            validation.request_validation(
                toolkit.client, AGENT, VALIDATOR, URI, from_address=OWNER
            )
        # The toolkit's own registry says yes; the bound one says no, and the
        # bound one is what the contract will ask.
        elsewhere.functions.isAuthorizedOrOwner.assert_called_with(OWNER, AGENT)


# ---- responding ----


class TestSubmitResponse:
    def test_the_named_validator_may_answer(self, vreg):
        toolkit, contract = vreg
        set_status(contract, Status())
        plan = validation.submit_validation_response(
            toolkit.client, REQUEST, 95, tag="code-audit", from_address=VALIDATOR
        )
        assert plan["summary"]["response"] == 95
        assert plan["summary"]["validator"] == VALIDATOR
        assert plan["calls"][0]["gas_key"] == "validation_response"

    def test_nobody_else_may(self, vreg):
        toolkit, contract = vreg
        set_status(contract, Status())
        with pytest.raises(ValidationError, match="cannot be reassigned"):
            validation.submit_validation_response(
                toolkit.client, REQUEST, 95, from_address=OWNER
            )

    @pytest.mark.parametrize("bad", [-1, 101, 255])
    def test_the_response_range_is_enforced_locally(self, vreg, bad):
        toolkit, contract = vreg
        set_status(contract, Status())
        with pytest.raises(ValidationError, match="between 0 and 100"):
            validation.submit_validation_response(
                toolkit.client, REQUEST, bad, from_address=VALIDATOR
            )

    def test_a_boolean_is_not_a_response(self, vreg):
        toolkit, contract = vreg
        set_status(contract, Status())
        with pytest.raises(ValidationError, match="whole number"):
            validation.submit_validation_response(
                toolkit.client, REQUEST, True, from_address=VALIDATOR
            )

    def test_answering_twice_says_what_it_replaces(self, vreg):
        """Progressive finality is an overwrite, not an append.

        The contract keeps one verdict per request and no history, so revising
        a score erases the previous one from storage entirely.
        """
        toolkit, contract = vreg
        set_status(contract, Status(response=40, tag="draft"))
        plan = validation.submit_validation_response(
            toolkit.client, REQUEST, 90, tag="final", from_address=VALIDATOR
        )
        assert plan["summary"]["replaces_response"] == 40
        assert any("overwrites" in w for w in plan["summary"]["warnings"])

    def test_a_bare_zero_verdict_warns_that_it_reads_as_silence(self, vreg):
        toolkit, contract = vreg
        set_status(contract, Status(response=50, tag="prior"))
        plan = validation.submit_validation_response(
            toolkit.client, REQUEST, 0, from_address=VALIDATOR
        )
        assert any(
            "identically to a request nobody has answered" in w
            for w in plan["summary"]["warnings"]
        )

    @pytest.mark.parametrize("value", [0, MAX_RESPONSE])
    def test_the_scale_ambiguity_is_stated(self, vreg, value):
        # 0/100 is pass/fail to some consumers and a score to others, and
        # nothing on-chain says which was meant.
        toolkit, contract = vreg
        set_status(contract, Status(response=50, tag="prior"))
        plan = validation.submit_validation_response(
            toolkit.client, REQUEST, value, tag="x", from_address=VALIDATOR
        )
        assert any("pass/fail" in w for w in plan["summary"]["warnings"])

    def test_an_unknown_request_cannot_be_answered(self, vreg):
        toolkit, contract = vreg
        set_status(contract, None)
        with pytest.raises(ValidationNotFound):
            validation.submit_validation_response(
                toolkit.client, REQUEST, 90, from_address=VALIDATOR
            )


# ---- through the tools ----


class TestTools:
    def test_a_request_works_through_the_tool(self, vreg, vtools):
        toolkit, contract = vreg
        set_status(contract, None)
        plan = vtools["request_validation"].invoke(
            {"agent": str(AGENT), "validator": VALIDATOR, "request_uri": URI}
        )
        assert plan["summary"]["action"] == "request_validation"
        assert plan["transactions"] is None

    def test_the_missing_validator_error_reaches_the_model_readably(self, vtools):
        with pytest.raises(ToolException, match="get_agent_validations"):
            vtools["get_validation_summary"].invoke({"agent": str(AGENT), "validators": []})

    def test_the_status_tool_surfaces_the_ambiguity(self, vreg, vtools):
        toolkit, contract = vreg
        set_status(contract, Status(response=0))
        result = vtools["get_validation_status"].invoke({"request_hash": REQUEST})
        assert result["has_response"] is None

    def test_registry_info_reports_the_configured_validation_registry(self, vreg):
        toolkit, contract = vreg
        contract.functions.getVersion.return_value.call.return_value = "2.0.0"
        info = toolkit.registry_info()
        assert info["validation_registry"]["address"] == Web3.to_checksum_address(
            VALIDATION_ADDRESS
        )
        assert info["validation_registry"]["version"] == "2.0.0"


def test_no_canonical_address_is_bundled():
    """§0: every validation address in the upstream table is zero.

    networks.py ships the identity and reputation pairs because those really
    are the same on every chain. If a validation address ever appeared there,
    the tools would silently switch themselves on and point at it -- so the
    absence is asserted rather than assumed.
    """
    from langchain_erc8004 import networks

    exported = {name for name in dir(networks) if name.isupper()}
    assert {"IDENTITY_MAINNET", "REPUTATION_MAINNET"} <= exported
    assert not [name for name in exported if "VALIDATION" in name]
    for chain in networks.KNOWN_NETWORKS.values():
        assert not hasattr(chain, "validation")
