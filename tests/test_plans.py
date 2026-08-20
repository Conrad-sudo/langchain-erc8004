"""Execution-plan construction, EOA rendering and gas policy (plans.py).

Ported from langchain-erc20's suite, because plans.py itself is a verbatim
port: keeping the tests alongside it means a divergence between the two
packages fails a build somewhere rather than drifting silently.

Everything downstream depends on this being right, so the plan shape and the
"only the first call's revert is fatal" rule are pinned here rather than
inferred from the write tools that use them.

Two things differ from the sibling suite, both consequences of ERC-8004 rather
than of the machinery: every call in this package has role `action` (there are
no approvals to sequence), so the gas_key is what distinguishes a register from
a give_feedback, and no registry function is payable.
"""

from unittest.mock import MagicMock

import pytest
from langchain_core.tools import ToolException
from web3 import Web3 as RealWeb3
from web3.exceptions import ContractCustomError, ContractLogicError, MismatchedABI

from langchain_erc8004.networks import IDENTITY_MAINNET, REPUTATION_MAINNET
from langchain_erc8004.plans import (
    DEFAULT_GAS,
    FALLBACK_GAS,
    ROLE_ACTION,
    GasConfig,
    build_plan,
    fee_params,
    gas_for,
    make_call,
    render_eoa,
)
from tests.web3_mocks import AGENT_OWNER

ENCODED = "0x095ea7b3deadbeef"

# gas_for takes an already-checksummed sender, since by the time a plan is
# being rendered the address has been through validation.
SENDER = RealWeb3.to_checksum_address(AGENT_OWNER)


@pytest.fixture
def w3():
    mock = MagicMock(name="w3")
    mock.eth.chain_id = 8453
    mock.eth.get_transaction_count.return_value = 7
    mock.eth.get_block.return_value = {"baseFeePerGas": 100}
    mock.eth.max_priority_fee = 2
    mock.eth.gas_price = 50
    mock.eth.estimate_gas.return_value = 40_000
    # An EOA sender by default: build_plan only preflights in calls mode when
    # the sender is a deployed contract, and a bare MagicMock is truthy.
    mock.eth.get_code.return_value = b""
    return mock


@pytest.fixture
def contract():
    mock = MagicMock(name="contract")
    mock.address = IDENTITY_MAINNET
    mock.encode_abi.return_value = ENCODED
    return mock


def call(role=ROLE_ACTION, gas_key=None, to=IDENTITY_MAINNET, description="test call"):
    return {
        "to": to,
        "value": 0,
        "data": ENCODED,
        "role": role,
        "description": description,
        **({"gas_key": gas_key} if gas_key else {}),
    }


class TestMakeCall:
    def test_builds_the_call_shape(self, contract):
        result = make_call(
            contract,
            "setAgentURI",
            [1, "ipfs://x"],
            role=ROLE_ACTION,
            description="Set agent URI",
        )
        assert result == {
            "to": IDENTITY_MAINNET,
            "value": 0,
            "data": ENCODED,
            "role": "action",
            "description": "Set agent URI",
        }

    def test_makes_no_rpc_calls(self, contract):
        # Pure encoding, so it works for an account that is not deployed yet.
        make_call(contract, "setAgentURI", [1, "ipfs://x"], role=ROLE_ACTION, description="x")
        contract.functions.setAgentURI.assert_not_called()

    def test_data_stays_a_hex_string(self, contract):
        # Plans are LangChain tool returns and must stay JSON-serialisable.
        result = make_call(contract, "register", [], role=ROLE_ACTION, description="x")
        assert isinstance(result["data"], str)

    def test_checksums_the_destination(self, contract):
        contract.address = IDENTITY_MAINNET.lower()
        result = make_call(contract, "register", [], role=ROLE_ACTION, description="x")
        assert result["to"] == IDENTITY_MAINNET

    def test_carries_value_for_payable_calls(self, contract):
        # No ERC-8004 registry function is payable, but the field is part of
        # the shared call shape and must survive: (to, value, data) is the
        # last point at which every account type still agrees.
        result = make_call(
            contract, "register", [], value=10**18, role=ROLE_ACTION, description="x"
        )
        assert result["value"] == 10**18

    def test_records_gas_key_when_it_differs_from_role(self, contract):
        result = make_call(
            contract,
            "register",
            [],
            role=ROLE_ACTION,
            description="x",
            gas_key="register",
        )
        assert result["gas_key"] == "register"

    def test_omits_gas_key_when_it_matches_the_role(self, contract):
        result = make_call(
            contract, "register", [], role="register", description="x", gas_key="register"
        )
        assert "gas_key" not in result

    @pytest.mark.parametrize("error", [MismatchedABI(), ValueError("bad arg")])
    def test_encoding_failure_becomes_a_tool_exception(self, contract, error):
        # A raw MismatchedABI would bypass handle_tool_error entirely.
        contract.encode_abi.side_effect = error
        with pytest.raises(ToolException, match="Could not encode"):
            make_call(contract, "giveFeedback", [], role=ROLE_ACTION, description="x")


class TestGasConfig:
    def test_looks_up_by_role_by_default(self):
        assert GasConfig().default_for(call(role="register")) == DEFAULT_GAS["register"]

    def test_gas_key_overrides_the_role(self):
        # Every call in this package is `action`, and a register costs nothing
        # like a give_feedback, so the gas_key is doing all the work here.
        cfg = GasConfig()
        assert cfg.default_for(call(gas_key="register")) == DEFAULT_GAS["register"]
        assert cfg.default_for(call(gas_key="give_feedback")) == DEFAULT_GAS["give_feedback"]

    def test_a_bare_action_call_falls_back(self):
        # The direct consequence of §2.4: "action" is not a gas key, so a call
        # that omits gas_key gets the roomy fallback rather than a wrong
        # specific limit. Over-estimating is refunded; under-estimating burns.
        assert GasConfig().default_for(call()) == FALLBACK_GAS

    def test_unknown_key_falls_back(self):
        assert GasConfig().default_for(call(gas_key="mystery")) == FALLBACK_GAS

    def test_overrides_are_respected(self):
        cfg = GasConfig(default_gas={**DEFAULT_GAS, "register": 1})
        assert cfg.default_for(call(gas_key="register")) == 1


class TestGasFor:
    def test_applies_the_buffer_to_a_successful_estimate(self, w3):
        cfg = GasConfig(gas_buffer=1.25)
        assert gas_for(w3, call(), SENDER, has_pending_prerequisite=False, cfg=cfg) == (
            50_000,
            True,
        )

    def test_first_call_revert_is_fatal(self, w3):
        # Nothing in the plan can excuse it, so the caller must hear about it.
        w3.eth.estimate_gas.side_effect = ContractLogicError("reverted")
        with pytest.raises(ToolException, match="would revert"):
            gas_for(w3, call(), SENDER, has_pending_prerequisite=False, cfg=GasConfig())

    def test_later_call_revert_falls_back_to_a_static_limit(self, w3):
        # The case this exists for here: register() followed by setMetadata()
        # on the agent it mints. The agent does not exist until call 1 is
        # mined, so call 2 cannot be simulated -- and the plan must still build.
        w3.eth.estimate_gas.side_effect = ContractLogicError("reverted")
        gas, estimated = gas_for(
            w3,
            call(gas_key="set_metadata"),
            SENDER,
            has_pending_prerequisite=True,
            cfg=GasConfig(),
        )
        assert gas == DEFAULT_GAS["set_metadata"]
        assert estimated is False

    def test_estimation_can_be_switched_off_entirely(self, w3):
        gas, estimated = gas_for(
            w3,
            call(gas_key="register"),
            SENDER,
            has_pending_prerequisite=False,
            cfg=GasConfig(estimate_gas=False),
        )
        assert (gas, estimated) == (DEFAULT_GAS["register"], False)
        w3.eth.estimate_gas.assert_not_called()


class TestFeeParams:
    def test_uses_eip1559_when_the_chain_reports_a_base_fee(self, w3):
        assert fee_params(w3) == {"maxFeePerGas": 202, "maxPriorityFeePerGas": 2}

    def test_falls_back_to_legacy_gas_price(self, w3):
        w3.eth.get_block.return_value = {}
        assert fee_params(w3) == {"gasPrice": 50}


class TestRenderEoa:
    def test_assigns_sequential_nonces(self, w3):
        txs, _ = render_eoa(w3, [call(), call(), call()], SENDER, None, GasConfig())
        assert [tx["nonce"] for tx in txs] == [7, 8, 9]

    def test_explicit_nonce_sets_the_starting_point(self, w3):
        txs, _ = render_eoa(w3, [call(), call()], SENDER, 42, GasConfig())
        assert [tx["nonce"] for tx in txs] == [42, 43]
        w3.eth.get_transaction_count.assert_not_called()

    def test_reads_the_fee_snapshot_once_per_plan(self, w3):
        # One consistent snapshot across the plan, not a fresh (possibly
        # inconsistent) one per call.
        render_eoa(w3, [call(), call(), call()], SENDER, None, GasConfig())
        assert w3.eth.get_block.call_count == 1

    def test_marks_whether_gas_was_estimated(self, w3):
        w3.eth.estimate_gas.side_effect = [40_000, ContractLogicError("reverted")]
        txs, estimated = render_eoa(
            w3,
            [call(gas_key="register"), call(gas_key="set_metadata")],
            SENDER,
            None,
            GasConfig(),
        )
        assert estimated == [True, False]
        assert txs[1]["gas"] == DEFAULT_GAS["set_metadata"]

    def test_a_transaction_carries_no_field_a_transaction_does_not_have(self, w3):
        """The rendered dict has to be signable exactly as returned.

        eth_account validates the dict it is handed and raises `TypeError:
        Unknown kwargs` on anything it does not recognise, so a single piece of
        metadata tucked in beside the real fields breaks the first thing every
        EOA consumer does. `gas_estimated` used to live here and did exactly
        that; it travels alongside now.
        """
        txs, estimated = render_eoa(w3, [call()], SENDER, None, GasConfig())
        assert set(txs[0]) == {
            "from",
            "to",
            "value",
            "data",
            "nonce",
            "chainId",
            "gas",
            "maxFeePerGas",
            "maxPriorityFeePerGas",
        }
        assert estimated == [True]

    def test_eth_account_signs_the_dict_exactly_as_returned(self, w3):
        """The README's flow, run for real rather than asserted about.

        The only check that actually establishes P1 is fixed: eth_account
        validates its input, so any stray key raises here and nowhere else.
        """
        from eth_account import Account

        account = Account.from_key("0x" + "11" * 32)
        txs, _ = render_eoa(w3, [call()], account.address, None, GasConfig())
        signed = account.sign_transaction(txs[0])
        assert signed.raw_transaction

    def test_carries_the_call_fields_through(self, w3):
        txs, _ = render_eoa(w3, [call(to=REPUTATION_MAINNET)], SENDER, None, GasConfig())
        assert txs[0]["to"] == REPUTATION_MAINNET
        assert txs[0]["data"] == ENCODED
        assert txs[0]["chainId"] == 8453


class TestBuildPlan:
    def test_eoa_mode_renders_transactions(self, w3):
        plan = build_plan(
            w3,
            calls=[call()],
            from_address=SENDER,
            summary={"note": "x"},
            tx_mode="eoa",
        )
        assert plan["chain_id"] == 8453
        assert plan["summary"] == {"note": "x"}
        assert len(plan["transactions"]) == 1

    def test_calls_mode_leaves_transactions_none(self, w3):
        plan = build_plan(w3, calls=[call()], from_address=SENDER, summary={}, tx_mode="calls")
        assert plan["transactions"] is None
        assert len(plan["calls"]) == 1

    def test_calls_mode_makes_no_eoa_rpc_calls(self, w3):
        # This assertion is what keeps tx_mode="calls" correct rather than
        # accidentally correct. A 4337 nonce is EntryPoint.getNonce(sender,
        # key), not an EOA transaction count; and eth_estimateGas with `from`
        # set to a smart account simulates the account calling itself as an
        # EOA, which is not how the EntryPoint invokes it.
        build_plan(
            w3,
            calls=[call(), call()],
            from_address=SENDER,
            summary={},
            tx_mode="calls",
            nonce=99,
        )
        w3.eth.get_transaction_count.assert_not_called()
        w3.eth.estimate_gas.assert_not_called()
        w3.eth.get_block.assert_not_called()

    def test_calls_are_always_present_in_both_modes(self, w3):
        for mode in ("eoa", "calls"):
            plan = build_plan(
                w3, calls=[call()], from_address=SENDER, summary={}, tx_mode=mode
            )
            assert plan["calls"][0]["data"] == ENCODED

    def test_gas_provenance_travels_beside_the_transactions(self, w3):
        w3.eth.estimate_gas.side_effect = [40_000, ContractLogicError("reverted")]
        plan = build_plan(
            w3,
            calls=[call(gas_key="register"), call(gas_key="set_metadata")],
            from_address=SENDER,
            summary={},
            tx_mode="eoa",
        )
        assert plan["gas_estimated"] == [True, False]
        assert len(plan["gas_estimated"]) == len(plan["transactions"])

    def test_calls_mode_reports_no_gas_provenance(self, w3):
        # Nothing was estimated, so claiming [] or [False] would both be
        # untrue. None matches `transactions`, which is absent for the same
        # reason.
        plan = build_plan(w3, calls=[call()], from_address=SENDER, summary={}, tx_mode="calls")
        assert plan["gas_estimated"] is None


class TestCallsModePreflight:
    """The guarantee "a plan certain to revert is never built", for 4337.

    In eoa mode the gas estimate simulates the call and a revert is fatal for
    free. Calls mode issues no gas call at all, so without a deliberate
    eth_call the guarantee held for everyone except the accounts that mode
    exists for -- and both of this package's ERC-721 paths revert for a
    contract that cannot answer onERC721Received.
    """

    def test_a_deployed_sender_is_simulated(self, w3):
        w3.eth.get_code.return_value = b"\x60\x80"
        build_plan(w3, calls=[call()], from_address=SENDER, summary={}, tx_mode="calls")
        assert w3.eth.call.call_count == 1
        # Still no nonce, gas or fee reads: that property is what calls mode is.
        w3.eth.get_transaction_count.assert_not_called()
        w3.eth.estimate_gas.assert_not_called()
        w3.eth.get_block.assert_not_called()

    def test_a_revert_refuses_the_plan_and_names_the_error(self, w3):
        from langchain_erc8004.plans import register_error_abi

        register_error_abi(
            [
                {
                    "type": "error",
                    "name": "ERC721InvalidReceiver",
                    "inputs": [{"name": "receiver", "type": "address"}],
                }
            ]
        )
        payload = "0x64a0ae92" + "00" * 12 + SENDER[2:].lower()
        w3.eth.get_code.return_value = b"\x60\x80"
        w3.eth.call.side_effect = ContractCustomError(payload, data=payload)
        with pytest.raises(ToolException, match="ERC721InvalidReceiver"):
            build_plan(
                w3,
                calls=[call(description="Register a new agent")],
                from_address=SENDER,
                summary={},
                tx_mode="calls",
            )

    def test_an_undeployed_sender_is_left_alone(self, w3):
        """A counterfactual 4337 account has no code to simulate.

        Worse than useless: _safeMint skips onERC721Received entirely for an
        address with no code, so simulating against the address as it is today
        would pass and then revert once the same UserOp's initCode deploys it.
        """
        w3.eth.get_code.return_value = b""
        build_plan(w3, calls=[call()], from_address=SENDER, summary={}, tx_mode="calls")
        w3.eth.call.assert_not_called()

    def test_estimate_gas_false_turns_simulation_off_in_both_modes(self, w3):
        w3.eth.get_code.return_value = b"\x60\x80"
        build_plan(
            w3,
            calls=[call()],
            from_address=SENDER,
            summary={},
            tx_mode="calls",
            gas_cfg=GasConfig(estimate_gas=False),
        )
        w3.eth.call.assert_not_called()

    def test_only_the_first_call_is_simulated(self, w3):
        # Same rule as gas_for: a later call may depend on state an earlier one
        # in the same batch has not applied yet.
        w3.eth.get_code.return_value = b"\x60\x80"
        build_plan(
            w3,
            calls=[call(), call(), call()],
            from_address=SENDER,
            summary={},
            tx_mode="calls",
        )
        assert w3.eth.call.call_count == 1


class TestDescribeRevert:
    """P4a: web3's own repr prints (message, data) -- for a custom error, the
    same hex twice, naming neither the call nor the error."""

    def test_a_known_selector_is_named(self, w3):
        payload = "0x7e273289" + f"{412:064x}"
        w3.eth.estimate_gas.side_effect = ContractCustomError(payload, data=payload)
        with pytest.raises(ToolException) as caught:
            gas_for(
                w3,
                call(description="Set metadata 'x' on agent 412"),
                SENDER,
                has_pending_prerequisite=False,
                cfg=GasConfig(),
            )
        message = str(caught.value)
        assert "Set metadata 'x' on agent 412" in message
        assert "ERC721NonexistentToken(uint256)" in message
        assert f"{412:064x}" in message

    def test_an_unknown_selector_says_so_rather_than_guessing(self, w3):
        payload = "0xaf5a7203" + "00" * 32
        w3.eth.estimate_gas.side_effect = ContractCustomError(payload, data=payload)
        with pytest.raises(ToolException, match="0xaf5a7203"):
            gas_for(
                w3,
                call(),
                SENDER,
                has_pending_prerequisite=False,
                cfg=GasConfig(),
            )

    def test_a_plain_revert_string_survives(self, w3):
        w3.eth.estimate_gas.side_effect = ContractLogicError(
            "execution reverted: invalid wallet sig"
        )
        with pytest.raises(ToolException, match="invalid wallet sig"):
            gas_for(w3, call(), SENDER, has_pending_prerequisite=False, cfg=GasConfig())

    def test_a_decoded_error_string_beats_its_own_payload(self, w3):
        """The standard Error(string) revert arrives decoded *and* raw.

        web3 puts the sentence in `message` and the ABI blob in `data`. Reading
        `data` first would replace "not the owner" with "custom error
        0x08c379a0, which is not in any ABI this package carries" -- strictly
        worse, and for the most common revert of all.
        """
        w3.eth.estimate_gas.side_effect = ContractLogicError(
            "execution reverted: not the owner", data="0x08c379a0" + "00" * 32
        )
        with pytest.raises(ToolException) as caught:
            gas_for(w3, call(), SENDER, has_pending_prerequisite=False, cfg=GasConfig())
        assert "not the owner" in str(caught.value)
        assert "0x08c379a0" not in str(caught.value)
