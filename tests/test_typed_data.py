"""
EIP-712 for setAgentWallet: the digest, the deadline, and who signs.

Binding a wallet is the only place this package prepares something to be
signed, and it is the fiddliest surface in the ERC. Four things are pinned:

  * **The digest.** Computed here by mirroring the Solidity, so it is checked
    two ways -- against a hand-computed vector, and against eth_account's
    entirely independent EIP-712 implementation. Either alone could be wrong
    in the same way as the code; together they cannot.
  * **The signer is `newWallet`.** Real keys sign real messages in these tests,
    and a signature from the owner is rejected with a message naming the swap.
  * **Deadlines come from chain time.** A host clock minutes out of step would
    otherwise produce "expired" or "deadline too far" from a caller who did
    nothing wrong.
  * **ERC-1271 still works.** A signature that does not recover to a *contract*
    wallet is not an error -- only that contract can judge it.
"""

from typing import Any

import pytest
from eth_account import Account
from eth_account.messages import encode_typed_data
from langchain_core.tools import ToolException
from web3 import Web3

from langchain_erc8004.client import AgentNotFound
from langchain_erc8004.registries import identity
from langchain_erc8004.registries.identity import IdentityWriteError, NotAuthorized
from langchain_erc8004.toolkit import ERC8004Toolkit
from langchain_erc8004.typed_data import (
    AGENT_WALLET_SET_TYPE,
    DEFAULT_DEADLINE_HEADROOM,
    ERC1271_ABI,
    EXPECTED_DOMAIN_NAME,
    EXPECTED_DOMAIN_VERSION,
    MAX_DEADLINE_DELAY,
    TypedDataError,
    agent_wallet_digest,
    build_agent_wallet_typed_data,
    code_kind,
    domain_separator,
)
from tests.web3_mocks import IDENTITY_MAINNET, IdentityEnv

AGENT = 412
NOW = 1_760_000_000

# Real keys: these tests sign for real, because "the wrong party signed" is the
# failure the whole module exists to catch and a stub signature cannot express it.
WALLET_KEY = "0x" + "11" * 32
OWNER_KEY = "0x" + "22" * 32
STRANGER_KEY = "0x" + "33" * 32
WALLET = Account.from_key(WALLET_KEY).address
OWNER = Account.from_key(OWNER_KEY).address
STRANGER = Account.from_key(STRANGER_KEY).address


@pytest.fixture
def ident(mock_web3):
    env = IdentityEnv(mock_web3)
    env.set_authorized(True)
    env.set_owner(OWNER)
    mock_web3.w3.eth.get_block.return_value = {"timestamp": NOW}
    mock_web3.w3.eth.get_code.return_value = b""
    return env


@pytest.fixture
def kit(mock_web3, ident):
    return ERC8004Toolkit(rpc_url="http://fake-rpc", tx_mode="calls", from_address=OWNER)


@pytest.fixture
def wtools(kit):
    return {t.name: t for t in kit.get_tools()}


def sign(typed_data, key=WALLET_KEY):
    """Sign typed data the way a wallet would, via eth_account."""
    signed = Account.sign_typed_data(key, full_message=typed_data)
    return "0x" + signed.signature.hex()


# ---- the digest ----


class TestDigest:
    def test_it_matches_a_hand_computed_vector(self):
        """Recomputed here from the primitives, independently of the module.

        The Solidity is:
            structHash = keccak256(abi.encode(TYPEHASH, agentId, newWallet, owner, deadline))
            digest     = keccak256(0x1901 ‖ domainSeparator ‖ structHash)

        Assembling it a second way in the test is the point -- a shared helper
        would make this assert only that the code equals itself.
        """
        from eth_abi.abi import encode as abi_encode

        type_hash = Web3.keccak(text=AGENT_WALLET_SET_TYPE)
        struct_hash = Web3.keccak(
            abi_encode(
                ["bytes32", "uint256", "address", "address", "uint256"],
                [type_hash, AGENT, WALLET, OWNER, NOW + 240],
            )
        )
        separator = Web3.keccak(
            abi_encode(
                ["bytes32", "bytes32", "bytes32", "uint256", "address"],
                [
                    Web3.keccak(
                        text="EIP712Domain(string name,string version,"
                        "uint256 chainId,address verifyingContract)"
                    ),
                    Web3.keccak(text=EXPECTED_DOMAIN_NAME),
                    Web3.keccak(text=EXPECTED_DOMAIN_VERSION),
                    8453,
                    IDENTITY_MAINNET,
                ],
            )
        )
        expected = Web3.keccak(b"\x19\x01" + separator + struct_hash)

        assert (
            agent_wallet_digest(
                agent_id=AGENT,
                new_wallet=WALLET,
                owner=OWNER,
                deadline=NOW + 240,
                chain_id=8453,
                verifying_contract=IDENTITY_MAINNET,
            )
            == expected
        )

    def test_it_matches_eth_accounts_independent_implementation(self, ident, kit):
        # Two implementations agreeing is much stronger than one being
        # self-consistent: eth_account encodes EIP-712 from the type strings,
        # this module assembles the hashes directly.
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        signable = encode_typed_data(full_message=result["typed_data"])
        theirs = Web3.keccak(b"\x19" + signable.version + signable.header + signable.body)
        assert result["digest"] == "0x" + theirs.hex()

    @pytest.mark.parametrize(
        ("field", "changed"),
        [
            ("agent_id", AGENT + 1),
            ("new_wallet", STRANGER),
            ("owner", STRANGER),
            ("deadline", NOW + 1),
            ("chain_id", 1),
            ("verifying_contract", STRANGER),
        ],
    )
    def test_every_field_changes_the_digest(self, field, changed):
        # Nothing in the struct may be cosmetic: a field the digest ignores is
        # a field an attacker can vary freely after the signature exists.
        base: dict[str, Any] = {
            "agent_id": AGENT,
            "new_wallet": WALLET,
            "owner": OWNER,
            "deadline": NOW,
            "chain_id": 8453,
            "verifying_contract": IDENTITY_MAINNET,
        }
        assert agent_wallet_digest(**{**base, field: changed}) != agent_wallet_digest(**base)

    def test_the_domain_separator_is_chain_specific(self):
        # A signature valid on Base must not be replayable on Ethereum.
        assert domain_separator(
            EXPECTED_DOMAIN_NAME, EXPECTED_DOMAIN_VERSION, 8453, IDENTITY_MAINNET
        ) != domain_separator(
            EXPECTED_DOMAIN_NAME, EXPECTED_DOMAIN_VERSION, 1, IDENTITY_MAINNET
        )


# ---- building the message ----


class TestBuildTypedData:
    def test_it_names_the_wallet_as_the_signer(self, ident, kit):
        # The documented trap: the natural assumption is that the owner signs.
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["signer"] == WALLET
        assert "NOT the agent's owner" in result["signer_note"]
        assert OWNER in result["signer_note"]

    def test_the_owner_comes_from_the_chain_not_the_caller(self, ident, kit):
        # A caller-supplied owner that is merely stale yields a signature over
        # a struct the contract will not reconstruct, so it is not a parameter.
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["typed_data"]["message"]["owner"] == OWNER
        ident.contract.functions.ownerOf.assert_called()

    def test_the_default_deadline_comes_from_the_block_not_the_clock(self, ident, kit):
        # time.time() would drift from chain time by however much the host
        # clock is out, producing "expired" or "deadline too far" from a
        # caller who did nothing wrong.
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["deadline"] == NOW + DEFAULT_DEADLINE_HEADROOM
        assert result["chain_timestamp"] == NOW
        assert result["expires_in_seconds"] == DEFAULT_DEADLINE_HEADROOM

    def test_the_default_leaves_room_inside_the_cap(self, ident, kit):
        assert DEFAULT_DEADLINE_HEADROOM < MAX_DEADLINE_DELAY
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["deadline"] <= result["chain_timestamp"] + MAX_DEADLINE_DELAY

    def test_a_deadline_beyond_the_window_is_refused(self, ident, kit):
        # The trap in the other direction: a generous deadline is rejected,
        # which is the opposite of every other expiry people have met.
        with pytest.raises(TypedDataError, match="deadline too far"):
            build_agent_wallet_typed_data(kit.client, AGENT, WALLET, deadline=NOW + 3600)

    def test_a_past_deadline_is_refused(self, ident, kit):
        with pytest.raises(TypedDataError, match="already in the past"):
            build_agent_wallet_typed_data(kit.client, AGENT, WALLET, deadline=NOW - 1)

    def test_a_deadline_at_the_boundary_is_accepted(self, ident, kit):
        assert build_agent_wallet_typed_data(
            kit.client, AGENT, WALLET, deadline=NOW + MAX_DEADLINE_DELAY
        )

    def test_a_very_tight_deadline_warns(self, ident, kit):
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET, deadline=NOW + 5)
        assert any("5 seconds are left" in w for w in result["warnings"])

    def test_the_zero_wallet_is_refused(self, ident, kit):
        with pytest.raises(TypedDataError, match="unset_agent_wallet"):
            build_agent_wallet_typed_data(kit.client, AGENT, "0x" + "00" * 20)

    def test_a_missing_agent_is_reported(self, ident, kit):
        ident.set_missing(AGENT, "ownerOf")
        with pytest.raises(AgentNotFound):
            build_agent_wallet_typed_data(kit.client, AGENT, WALLET)

    def test_nothing_is_signed_or_sent(self, ident, kit):
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert "transactions" not in result
        assert "calls" not in result
        assert not kit.client.w3.eth.send_raw_transaction.called


class TestDomainDrift:
    def test_the_live_domain_is_read_not_assumed(self, ident, kit):
        # These are UUPS proxies; the domain a signature is checked against can
        # change under the package, and a stale one recovers to nothing.
        ident.contract.functions.eip712Domain.return_value.call.side_effect = lambda: (
            b"\x0f",
            "SomethingElse",
            "2",
            8453,
            IDENTITY_MAINNET,
            b"\x00" * 32,
            [],
        )
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["typed_data"]["domain"]["name"] == "SomethingElse"
        assert any("check for a package update" in w for w in result["warnings"])

    def test_an_unreadable_domain_falls_back_and_says_so(self, ident, kit):
        ident.contract.functions.eip712Domain.return_value.call.side_effect = ValueError(
            "no such function"
        )
        result = build_agent_wallet_typed_data(kit.client, AGENT, WALLET)
        assert result["typed_data"]["domain"]["name"] == EXPECTED_DOMAIN_NAME
        assert any("Could not read eip712Domain" in w for w in result["warnings"])


# ---- consuming the signature ----


class TestSetAgentWallet:
    def build(self, kit, wallet=WALLET):
        return build_agent_wallet_typed_data(kit.client, AGENT, wallet)

    def test_a_wallet_signature_is_accepted(self, ident, kit):
        prepared = self.build(kit)
        plan = identity.set_agent_wallet(
            kit.client,
            AGENT,
            WALLET,
            prepared["deadline"],
            sign(prepared["typed_data"]),
            from_address=OWNER,
        )
        assert plan["summary"]["new_wallet"] == WALLET
        assert plan["summary"]["owner"] == OWNER
        assert plan["calls"]

    def test_an_owner_signature_names_the_swap(self, ident, kit):
        """The headline failure mode, caught before a fee is spent.

        Signing with the owner's key is the natural mistake, and on-chain it
        surfaces as "invalid wallet sig" with nothing to say which party got it
        wrong.
        """
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError) as err:
            identity.set_agent_wallet(
                kit.client,
                AGENT,
                WALLET,
                prepared["deadline"],
                sign(prepared["typed_data"], OWNER_KEY),
                from_address=OWNER,
            )
        assert "made by the agent's owner" in str(err.value)
        assert WALLET in str(err.value)

    def test_a_third_party_signature_is_refused(self, ident, kit):
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError, match="recovers to"):
            identity.set_agent_wallet(
                kit.client,
                AGENT,
                WALLET,
                prepared["deadline"],
                sign(prepared["typed_data"], STRANGER_KEY),
                from_address=OWNER,
            )

    def test_a_changed_deadline_invalidates_the_signature(self, ident, kit):
        # The deadline is inside the signed struct, so "just extend it" does
        # not work -- a fresh signature is needed.
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError, match="fresh signature"):
            identity.set_agent_wallet(
                kit.client,
                AGENT,
                WALLET,
                prepared["deadline"] + 1,
                sign(prepared["typed_data"]),
                from_address=OWNER,
            )

    def test_garbage_is_refused_when_the_wallet_is_an_eoa(self, ident, kit):
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError, match="no code"):
            identity.set_agent_wallet(
                kit.client, AGENT, WALLET, prepared["deadline"], "0xdead", from_address=OWNER
            )

    def test_a_contract_wallet_that_cannot_be_asked_is_left_to_erc1271(
        self, ident, kit, mock_web3
    ):
        # The registry falls back to isValidSignature against newWallet. When
        # that staticcall cannot be made -- it reverts, or the address has no
        # such function -- the signature is genuinely unjudgeable from here,
        # and refusing it would lock those wallets out.
        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        mock_web3.set_erc1271(WALLET, None)
        prepared = self.build(kit)
        plan = identity.set_agent_wallet(
            kit.client, AGENT, WALLET, prepared["deadline"], "0xdead", from_address=OWNER
        )
        assert any("ERC-1271" in w for w in plan["summary"]["warnings"])

    def test_a_contract_wallet_that_rejects_the_signature_is_refused(
        self, ident, kit, mock_web3
    ):
        """P2: "cannot be checked from here" was not true.

        The package holds the digest and an RPC connection, so it can make the
        same staticcall the registry will make. Until it did, a signature a
        smart-contract wallet was always going to reject built a plan, and the
        transaction reverted on-chain after the fee was spent -- the exact
        failure the wrong-signer check exists to prevent, one address type
        over. Observed against a real ERC-7579 account answering 0xffffffff.
        """
        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        mock_web3.set_erc1271(WALLET, False)
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError) as err:
            identity.set_agent_wallet(
                kit.client, AGENT, WALLET, prepared["deadline"], "0xdead", from_address=OWNER
            )
        assert "isValidSignature rejects it" in str(err.value)
        assert "invalid wallet sig" in str(err.value)

    def test_a_contract_wallet_that_accepts_the_signature_is_allowed(
        self, ident, kit, mock_web3
    ):
        # A wallet's own rules define who speaks for it, and this one says the
        # signature is good. The registry asks the same question and gets the
        # same answer, so refusing here would be refusing a transaction that
        # works.
        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        mock_web3.set_erc1271(WALLET, True)
        prepared = self.build(kit)
        plan = identity.set_agent_wallet(
            kit.client, AGENT, WALLET, prepared["deadline"], "0xdead", from_address=OWNER
        )
        assert any("isValidSignature accepts it" in w for w in plan["summary"]["warnings"])
        assert plan["calls"]

    def test_the_digest_asked_about_is_the_one_that_was_signed(self, ident, kit, mock_web3):
        """Not the arguments passed in -- the message the wallet was shown.

        A staticcall about some other digest would answer a question nobody
        asked, and would pass or fail for reasons unrelated to this plan.
        """
        from langchain_erc8004.typed_data import agent_wallet_digest

        mock_web3.w3.eth.get_code.return_value = b"\x60\x80"
        mock_web3.set_erc1271(WALLET, True)
        prepared = self.build(kit)
        identity.set_agent_wallet(
            kit.client, AGENT, WALLET, prepared["deadline"], "0xdead", from_address=OWNER
        )
        expected = agent_wallet_digest(
            agent_id=AGENT,
            new_wallet=WALLET,
            owner=OWNER,
            deadline=prepared["deadline"],
            chain_id=kit.chain_id,
            verifying_contract=kit.client.identity_registry,
        )
        asked = mock_web3.contract_for(WALLET, ERC1271_ABI).functions.isValidSignature
        assert asked.call_args.args[0] == expected

    def test_a_delegated_eoa_is_not_a_contract_wallet(self, ident, kit, mock_web3):
        """EIP-7702 code is not a smart-contract wallet, and "has code" is not
        the test.

        A delegated EOA carries `0xef0100 ‖ address` -- 23 bytes of code that
        still signs with its own key, which the registry's own comment calls
        out ("EOAs + EIP-7702 delegated EOAs"). Found on Base: a throwaway
        address used in a live probe turned out to carry a delegation, and a
        deliberately wrong signature was waved through as "might be ERC-1271"
        until the chain rejected it.
        """
        mock_web3.w3.eth.get_code.return_value = b"\xef\x01\x00" + b"\x11" * 20
        prepared = self.build(kit)
        plan = identity.set_agent_wallet(
            kit.client,
            AGENT,
            WALLET,
            prepared["deadline"],
            sign(prepared["typed_data"], STRANGER_KEY),
            from_address=OWNER,
        )
        warnings = " ".join(plan["summary"]["warnings"])
        assert "EIP-7702" in warnings
        assert "probably wrong" in warnings
        assert STRANGER in warnings

    @pytest.mark.parametrize(
        "code",
        [b"", b"\x60\x80", b"\xef\x01\x00" + b"\x11" * 20],
        ids=["eoa", "contract", "delegated-eoa"],
    )
    def test_an_owner_signature_is_fatal_unless_the_wallet_itself_accepts_it(
        self, ident, kit, mock_web3, code
    ):
        """The owner is not the party whose consent is being recorded.

        For an EOA wallet that settles it. For a wallet with code the wallet
        decides -- and here it is asked and says no, which is what makes this
        fatal rather than a warning. A wallet that *does* accept the owner's
        key has genuinely consented, and that case is
        test_a_contract_wallet_that_accepts_the_signature_is_allowed.
        """
        mock_web3.set_erc1271(WALLET, False)
        mock_web3.w3.eth.get_code.return_value = code
        prepared = self.build(kit)
        with pytest.raises(IdentityWriteError, match="made by the agent's owner"):
            identity.set_agent_wallet(
                kit.client,
                AGENT,
                WALLET,
                prepared["deadline"],
                sign(prepared["typed_data"], OWNER_KEY),
                from_address=OWNER,
            )

    def test_an_expired_deadline_is_refused(self, ident, kit):
        prepared = self.build(kit)
        signature = sign(prepared["typed_data"])
        with pytest.raises(TypedDataError, match="expired"):
            identity.set_agent_wallet(
                kit.client, AGENT, WALLET, NOW - 10, signature, from_address=OWNER
            )

    def test_an_unauthorised_sender_is_refused(self, ident, kit):
        ident.set_authorized(False)
        prepared = self.build(kit)
        with pytest.raises(NotAuthorized, match="set the wallet of"):
            identity.set_agent_wallet(
                kit.client,
                AGENT,
                WALLET,
                prepared["deadline"],
                sign(prepared["typed_data"]),
                from_address=STRANGER,
            )

    def test_the_remaining_time_is_reported(self, ident, kit):
        prepared = self.build(kit)
        plan = identity.set_agent_wallet(
            kit.client,
            AGENT,
            WALLET,
            prepared["deadline"],
            sign(prepared["typed_data"]),
            from_address=OWNER,
        )
        assert plan["summary"]["expires_in_seconds"] == DEFAULT_DEADLINE_HEADROOM
        assert any("Submit within" in w for w in plan["summary"]["warnings"])


class TestUnsetAgentWallet:
    def test_it_needs_no_signature(self, ident, kit):
        ident.set_wallet(WALLET)
        plan = identity.unset_agent_wallet(kit.client, AGENT, from_address=OWNER)
        assert plan["summary"]["current_wallet"] == WALLET
        assert plan["summary"]["was_set"] is True

    def test_clearing_an_already_empty_wallet_says_so(self, ident, kit):
        ident.set_wallet("0x" + "00" * 20)
        plan = identity.unset_agent_wallet(kit.client, AGENT, from_address=OWNER)
        assert plan["summary"]["was_set"] is False
        assert any("changes nothing" in w for w in plan["summary"]["warnings"])

    def test_an_unauthorised_sender_is_refused(self, ident, kit):
        ident.set_authorized(False)
        with pytest.raises(NotAuthorized, match="unset the wallet of"):
            identity.unset_agent_wallet(kit.client, AGENT, from_address=STRANGER)

    def test_the_consequence_is_stated(self, ident, kit):
        ident.set_wallet(WALLET)
        plan = identity.unset_agent_wallet(kit.client, AGENT, from_address=OWNER)
        assert any("no operational wallet" in w for w in plan["summary"]["warnings"])


# ---- the toolkit surface ----


class TestTools:
    def test_the_wallet_tools_are_registered(self, tools):
        assert {
            "build_agent_wallet_typed_data",
            "set_agent_wallet",
            "unset_agent_wallet",
        } <= set(tools)

    def test_the_full_flow_works_through_the_tools(self, ident, wtools):
        prepared = wtools["build_agent_wallet_typed_data"].invoke(
            {"agent": str(AGENT), "new_wallet": WALLET}
        )
        plan = wtools["set_agent_wallet"].invoke(
            {
                "agent": str(AGENT),
                "new_wallet": WALLET,
                "deadline": prepared["deadline"],
                "signature": sign(prepared["typed_data"]),
            }
        )
        assert plan["summary"]["action"] == "set_agent_wallet"
        assert plan["transactions"] is None

    def test_the_wrong_signer_reaches_the_model_readably(self, ident, wtools):
        prepared = wtools["build_agent_wallet_typed_data"].invoke(
            {"agent": str(AGENT), "new_wallet": WALLET}
        )
        with pytest.raises(ToolException, match="made by the agent's owner"):
            wtools["set_agent_wallet"].invoke(
                {
                    "agent": str(AGENT),
                    "new_wallet": WALLET,
                    "deadline": prepared["deadline"],
                    "signature": sign(prepared["typed_data"], OWNER_KEY),
                }
            )

    def test_the_typed_data_survives_a_transcript(self, ident, wtools):
        import json

        prepared = wtools["build_agent_wallet_typed_data"].invoke(
            {"agent": str(AGENT), "new_wallet": WALLET}
        )
        # It has to reach a signer through JSON, so no bytes may leak into it.
        assert json.loads(json.dumps(prepared))["digest"] == prepared["digest"]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (b"", "eoa"),
        (b"\x60\x80\x60\x40", "contract"),
        (b"\xef\x01\x00" + b"\xab" * 20, "delegated"),
    ],
)
def test_code_kind_separates_delegation_from_a_real_contract(code, expected):
    # The distinction the whole ERC-1271 fallback decision hangs on.
    assert code_kind(code) == expected
