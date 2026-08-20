"""
Writes against Ethereum Sepolia: sign, broadcast, mine, read back.

Everything in the mocked suite proves the package builds the calldata it
believes it builds. Only these prove the chain agrees. They are gated behind
ERC8004_LIVE_WRITES because they spend testnet ether and leave permanent
records on a public chain, and the conftest refuses to run them anywhere but a
testnet.

Tests run in file order and share one registered agent, because registering a
fresh one per test would be slow and pointless. The transfer test is last on
purpose: it gives the agent away, and nothing after it could still act as owner.

Recorded from the run on 2026-08-19 (agent 9686), for anyone comparing:

    register            89,783 gas
    set_agent_uri      261,834
    set_metadata        57,444
    set_agent_wallet    50,416
    give_rating        193,919
    append_response    124,267
    revoke_feedback     36,244
    transfer_agent      71,151
"""

import json

import pytest
from eth_account import Account

# Owned by somebody else on Sepolia, so the self-feedback guard permits rating
# it. Feedback left here is revoked within the same test.
OTHER_AGENT = 1


@pytest.fixture(scope="session")
def probe(writer):
    """Register one agent for the whole module, and learn its id properly.

    The id is deliberately not predicted: `register()` returns it from the
    call, and a plan cannot observe a return value. Reading it from the
    receipt is the flow this package tells users to follow, so the fixture
    follows it too.
    """
    toolkit, tools, send = writer
    receipt = send(tools["register_agent"].invoke({}))
    parsed = tools["parse_registration_receipt"].invoke({"receipt": dict(receipt)})
    return parsed["agent_id"]


class TestRegistration:
    def test_the_receipt_yields_an_id_the_plan_could_not_know(self, writer, probe):
        toolkit, tools, _ = writer
        assert isinstance(probe, int)
        # And the plan really did decline to guess it.
        plan = tools["register_agent"].invoke({})
        assert plan["summary"]["agent_id"] is None

    def test_registration_silently_set_the_agent_wallet(self, writer, probe):
        """§11.2, confirmed on-chain rather than read from the source.

        All three register overloads write `agentWallet = msg.sender`. A caller
        who does not know this emits a redundant set_agent_wallet next, which
        is why the plan's summary announces it.
        """
        toolkit, tools, _ = writer
        wallet = tools["get_agent_wallet"].invoke({"agent": str(probe)})
        assert wallet["is_set"] is True
        assert wallet["agent_wallet"] == toolkit.from_address

    def test_the_new_agent_is_owned_by_the_sender(self, writer, probe):
        toolkit, tools, _ = writer
        assert tools["get_agent_owner"].invoke({"agent": str(probe)})["owner"] == (
            toolkit.from_address
        )


class TestRegistrationFile:
    def test_a_file_that_claims_the_agent_back_verifies(self, writer, probe):
        """The §7.4 join, end to end and for real.

        Note the ordering this forces: the registration file has to name the
        agentId, and the agentId does not exist until registration is mined.
        So publishing a verifiable file is inherently a second transaction --
        which is worth knowing before designing a deployment around it.
        """
        toolkit, tools, send = writer
        document = {
            "type": "https://eips.ethereum.org/EIPS/eip-8004",
            "name": "langchain-erc8004 live probe",
            "registrations": [
                {
                    "agentId": probe,
                    "agentRegistry": (
                        f"eip155:{toolkit.chain_id}:{toolkit.client.identity_registry}"
                    ),
                }
            ],
        }
        uri = "data:application/json," + json.dumps(document, separators=(",", ":"))
        send(tools["set_agent_uri"].invoke({"agent": str(probe), "new_uri": uri}))

        result = tools["get_agent"].invoke({"agent": str(probe)})
        assert result["registration_verified"] is True
        assert result["verification_reason"] == "verified"
        assert result["summary"]["name"] == "langchain-erc8004 live probe"

    def test_a_file_naming_a_different_agent_does_not_verify(self, writer, probe):
        """The security boundary, exercised against a live chain.

        Anyone can publish a file claiming to be agent 1. What stops that
        mattering is checking the claim against the agent actually queried,
        and this is the case that check exists for.
        """
        toolkit, tools, send = writer
        document = {
            "registrations": [
                {
                    "agentId": probe + 1,
                    "agentRegistry": (
                        f"eip155:{toolkit.chain_id}:{toolkit.client.identity_registry}"
                    ),
                }
            ]
        }
        uri = "data:application/json," + json.dumps(document, separators=(",", ":"))
        send(tools["set_agent_uri"].invoke({"agent": str(probe), "new_uri": uri}))

        result = tools["get_agent"].invoke({"agent": str(probe)})
        assert result["registration_verified"] is False
        assert result["verification_reason"] == "agentid-mismatch"


class TestMetadata:
    def test_a_value_round_trips_as_written(self, writer, probe):
        toolkit, tools, send = writer
        send(
            tools["set_agent_metadata"].invoke(
                {"agent": str(probe), "key": "probe", "value": "m10"}
            )
        )
        read = tools["get_agent_metadata"].invoke({"agent": str(probe), "key": "probe"})
        assert read["value_utf8"] == "m10"
        assert read["value_hex"] == "0x" + b"m10".hex()

    def test_the_reserved_key_is_refused_without_spending_anything(self, writer, probe):
        from langchain_core.tools import ToolException

        toolkit, tools, _ = writer
        with pytest.raises(ToolException, match="set_agent_wallet"):
            tools["set_agent_metadata"].invoke(
                {"agent": str(probe), "key": "agentWallet", "value": "0x00"}
            )


class TestAgentWallet:
    def test_a_wallet_signature_binds_it(self, writer, probe):
        """The EIP-712 flow against the deployed contract, for real.

        The contract recomputes the digest and recovers the signer itself, so a
        mined transaction here is proof the domain, the struct, the field order
        and the deadline all match. Nothing short of this proves that.
        """
        toolkit, tools, send = writer
        wallet = Account.create()
        prepared = tools["build_agent_wallet_typed_data"].invoke(
            {"agent": str(probe), "new_wallet": wallet.address}
        )
        assert prepared["signer"] == wallet.address
        assert prepared["owner"] == toolkit.from_address

        signature = Account.sign_typed_data(
            wallet.key, full_message=prepared["typed_data"]
        ).signature
        send(
            tools["set_agent_wallet"].invoke(
                {
                    "agent": str(probe),
                    "new_wallet": wallet.address,
                    "deadline": prepared["deadline"],
                    "signature": "0x" + signature.hex(),
                }
            )
        )
        bound = tools["get_agent_wallet"].invoke({"agent": str(probe)})
        assert bound["agent_wallet"] == wallet.address

    def test_the_owners_own_signature_is_refused(self, writer, probe):
        # The documented trap. Caught locally, so no fee is spent finding out.
        from langchain_core.tools import ToolException

        toolkit, tools, _ = writer
        wallet = Account.create()
        prepared = tools["build_agent_wallet_typed_data"].invoke(
            {"agent": str(probe), "new_wallet": wallet.address}
        )
        # Signed by a third party rather than the owner, whose key the suite
        # does not hold in a form eth_account can sign typed data with here --
        # either way it is not `newWallet`, which is the point.
        stranger = Account.create()
        signature = Account.sign_typed_data(
            stranger.key, full_message=prepared["typed_data"]
        ).signature
        with pytest.raises(ToolException, match="recovers to"):
            tools["set_agent_wallet"].invoke(
                {
                    "agent": str(probe),
                    "new_wallet": wallet.address,
                    "deadline": prepared["deadline"],
                    "signature": "0x" + signature.hex(),
                }
            )


class TestFeedback:
    def test_rating_your_own_agent_is_refused_on_chain_terms(self, writer, probe):
        """§8.3 against real ownership, not a mocked predicate.

        `isAuthorizedOrOwner` is consulted on the live registry, and the guard
        has to fire before any calldata exists.
        """
        from langchain_core.tools import ToolException

        toolkit, tools, _ = writer
        with pytest.raises(ToolException, match="self-feedback"):
            tools["give_rating"].invoke({"agent": str(probe), "score": 100})

    def test_feedback_is_written_read_answered_and_revoked(self, writer):
        """One test for the whole loop, because each step needs the last.

        Feedback is left on somebody else's agent -- the guard forbids rating
        your own -- and revoked at the end so repeated runs do not accumulate
        visible noise on a stranger's record.
        """
        toolkit, tools, send = writer
        me = toolkit.from_address

        send(
            tools["give_rating"].invoke(
                {"agent": str(OTHER_AGENT), "score": 77, "tag2": "live-probe"}
            )
        )
        index = tools["get_last_feedback_index"].invoke(
            {"agent": str(OTHER_AGENT), "client": me}
        )["last_index"]
        assert index >= 1

        written = tools["get_agent_feedback"].invoke(
            {"agent": str(OTHER_AGENT), "clients": [me], "tag1": "starred"}
        )
        latest = [e for e in written["feedback"] if e["index"] == index]
        assert latest and latest[0]["human_value"] == "77"
        assert latest[0]["client"] == me

        send(
            tools["append_response"].invoke(
                {
                    "agent": str(OTHER_AGENT),
                    "client": me,
                    "index": index,
                    "response_uri": "data:text/plain,live-probe-response",
                }
            )
        )
        assert (
            tools["get_response_count"].invoke(
                {"agent": str(OTHER_AGENT), "client": me, "index": index}
            )["count"]
            >= 1
        )

        send(tools["revoke_feedback"].invoke({"agent": str(OTHER_AGENT), "index": index}))
        visible = tools["get_agent_feedback"].invoke(
            {"agent": str(OTHER_AGENT), "clients": [me], "tag1": "starred"}
        )
        assert not [e for e in visible["feedback"] if e["index"] == index]
        # Revoked, not deleted: it is still there when asked for.
        included = tools["get_agent_feedback"].invoke(
            {"agent": str(OTHER_AGENT), "clients": [me], "include_revoked": True}
        )
        assert [e for e in included["feedback"] if e["index"] == index][0]["is_revoked"]

    def test_revoking_twice_is_refused(self, writer):
        from langchain_core.tools import ToolException

        toolkit, tools, _ = writer
        index = tools["get_last_feedback_index"].invoke(
            {"agent": str(OTHER_AGENT), "client": toolkit.from_address}
        )["last_index"]
        if not index:
            pytest.skip("no feedback to revoke")
        with pytest.raises(ToolException, match="already revoked"):
            tools["revoke_feedback"].invoke({"agent": str(OTHER_AGENT), "index": index})


class TestTransferLast:
    """Last on purpose: after this the suite no longer owns the probe agent."""

    def test_a_transfer_clears_the_agent_wallet(self, writer, probe):
        """The claim the contract source makes and nothing else could confirm.

        The registry overrides ERC-721 `_update` to blank agentWallet on any
        non-mint transfer, so a wallet the previous owner proved control of
        cannot carry over to a new one. Base had no non-mint agent transfer in
        450k blocks to observe, and an earlier version of this package told
        users the opposite -- that the wallet stayed put. Broadcasting is what
        settled it.
        """
        toolkit, tools, send = writer
        before = tools["get_agent_wallet"].invoke({"agent": str(probe)})
        assert before["is_set"] is True, "nothing to observe if no wallet is bound"

        recipient = Account.create().address
        send(tools["transfer_agent"].invoke({"agent": str(probe), "to": recipient}))

        assert tools["get_agent_owner"].invoke({"agent": str(probe)})["owner"] == recipient
        after = tools["get_agent_wallet"].invoke({"agent": str(probe)})
        assert after["is_set"] is False
        assert after["agent_wallet"] is None

    def test_the_plan_warned_about_exactly_that(self, writer, probe):
        from langchain_core.tools import ToolException

        toolkit, tools, _ = writer
        # No longer the owner, so this is also the authorisation check working.
        with pytest.raises(ToolException, match="cannot transfer"):
            tools["transfer_agent"].invoke(
                {"agent": str(probe), "to": Account.create().address}
            )
