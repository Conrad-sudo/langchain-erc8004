"""
Execution plans: the shape every write tool returns.

A plan is an ordered list of account-agnostic calls, optionally rendered as
signable EOA transactions:

    {
      "calls": [{"to", "value", "data", "role", "description"}, ...],
      "transactions": [...] | None,
      "gas_estimated": [True, ...] | None,
      "chain_id": 1,
      "summary": {...},
    }

Everything in `transactions[i]` is a transaction field and nothing else, so a
dict can go straight to `eth_account.sign_transaction` untouched. Whether each
gas limit came from a live estimate or the static table is recorded alongside,
in `gas_estimated[i]`, rather than inside the dict where it would make signing
raise `TypeError: Unknown kwargs`.

(to, value, data) is the last point at which every account type still agrees.
An EOA transaction is that plus nonce/gas/fees; an ERC-7579 Execution is
exactly that; a Safe MultiSend entry is that plus an operation byte; an
ERC-4337 UserOp wraps a batch of them in the account's own callData. Anything
more specific would force this package to pick one account standard and be
wrong for the rest; anything less specific would not be executable.

The same logic exists in langchain-uniswap-v2 as private methods on its
toolkit class (_call/_plan/_render_eoa/_gas_for). Kept as free functions here
so it is testable on its own and has no hidden dependency on toolkit state --
keep the two behaviourally in sync, and copy any plan-shape test across.
"""

# Mirrored in langchain-erc20/plans.py and langchain-uniswap-v2/plans.py -- keep in sync.

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from eth_typing import ChecksumAddress
from langchain_core.tools import ToolException
from web3 import Web3
from web3.contract import Contract
from web3.exceptions import ContractLogicError, MismatchedABI, Web3Exception

# Static gas-limit fallback per call, used when a call's gas cannot be
# estimated because it depends on an earlier, not-yet-mined call in the same
# plan. Keyed by a call's gas_key (defaulting to its role) so that, for
# example, a register action and a give_feedback action do not share one
# limit -- in this package every role is `action`, so the gas_key is what
# actually distinguishes them.
#
# set_metadata and give_feedback scale with string length: keep estimation
# on by default and treat these as the fallback only.
#
# Measured against Base mainnet on 2026-08-19 with eth_estimateGas, from the
# real owner of agent 1, rather than reasoned about. The estimates below the
# entries are what that returned; the entries sit above the realistic worst
# case, because unused gas is refunded and an under-estimate burns the fee and
# reverts.
#
# The counterintuitive one is set_agent_uri. Its cost tracks the *larger* of
# the old and new URI, since that is how many storage slots get touched:
# writing ~250 characters onto an agent with none costs 216k (zero->nonzero
# slots at 20k each), replacing that with a similar length costs 68k
# (nonzero->nonzero at 5k), and overwriting agent 1's 2.3KB data: URI with 19
# characters costs 406k because every slot past the new length is still
# cleared. The old 120_000 here would have run out of gas on any established
# agent.
DEFAULT_GAS = {
    "register": 300_000,  # 92k bare, 163k with a URI, 226k with 2 metadata entries
    "set_agent_uri": 450_000,  # 406k over a 2.3KB URI; tracks max(old, new) length
    "set_metadata": 350_000,  # 58k for 6 bytes, 809k for 1KB -- genuinely unbounded
    "set_agent_wallet": 130_000,  # includes an ECDSA recover or an ERC-1271 staticcall
    "unset_agent_wallet": 60_000,
    "give_feedback": 250_000,  # 176k for a plain rating; scales with the strings
    "revoke_feedback": 60_000,
    "append_response": 150_000,
    "validation_request": 150_000,
    "validation_response": 150_000,
    "transfer_agent": 90_000,  # 77k to an EOA; a contract recipient costs more
}

# For a gas_key with no registered default. Deliberately roomy: an
# over-estimate costs nothing (unused gas is refunded), an under-estimate
# burns the fee and reverts.
FALLBACK_GAS = 300_000

ROLE_APPROVE = "approve"
ROLE_APPROVE_RESET = "approve_reset"
ROLE_ACTION = "action"


@dataclass
class GasConfig:
    """How EOA rendering sizes each transaction's gas limit.

    `estimate_gas` is also the switch for simulating a call at all: in
    "calls" mode there is no gas limit to size, but the same eth_call is what
    catches a revert before a plan is handed to a smart account. Turning it
    off means "do not ask the node to run this", in either mode.
    """

    estimate_gas: bool = True
    gas_buffer: float = 1.25
    default_gas: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_GAS))

    def default_for(self, call: dict) -> int:
        return self.default_gas.get(gas_key_of(call), FALLBACK_GAS)


# Custom-error selectors, filled by register_error_abi() at import time so a
# revert can be named instead of quoted as hex. Solidity 0.8 custom errors
# reach web3 as four bytes plus ABI-encoded arguments and nothing decodes them
# by default: `ERC721InvalidReceiver(0xAcc0…)` and `0x64a0ae92000000…` are the
# same fact, and only one of them tells a caller what to change.
_ERROR_SIGNATURES: dict[str, str] = {}


def _abi_type(entry: Any) -> str:
    """An ABI parameter's canonical type, expanding tuples.

    `entry["type"]` is "tuple[]" for a struct array, which hashes to the wrong
    selector -- the components have to be spelled out.
    """
    kind = entry["type"]
    if kind.startswith("tuple"):
        inner = ",".join(_abi_type(component) for component in entry.get("components", []))
        return f"({inner}){kind[len('tuple') :]}"
    return kind


def register_error_abi(abi: Iterable[Any]) -> None:
    """Teach revert decoding the custom errors declared in one contract ABI.

    Call once per contract at import time. Selectors are global because a
    revert arrives as four bytes with no indication of which contract raised
    it, and a collision across two registries would be a keccak collision.
    """
    for entry in abi:
        if entry.get("type") != "error":
            continue
        signature = (
            entry["name"]
            + "("
            + ",".join(_abi_type(item) for item in entry.get("inputs", []))
            + ")"
        )
        _ERROR_SIGNATURES["0x" + Web3.keccak(text=signature)[:4].hex()] = signature


def describe_revert(err: Exception, call: dict) -> str:
    """A revert rendered as a sentence rather than as web3's exception repr.

    ContractLogicError carries (message, data) and its default str() is that
    tuple -- for a custom error both halves are the same hex string, printed
    twice, naming neither the call that failed nor the error that was raised.

    The prose message wins whenever there is one. web3 already decodes the
    standard `Error(string)` revert into it, and "execution reverted: not
    owner" beats anything reconstructed from the selector; only when the
    message is itself the raw payload -- which is what happens for a custom
    error -- is there anything left to decode.
    """
    message = getattr(err, "message", None) or str(err)
    readable = message if isinstance(message, str) and not _is_hex_payload(message) else None
    if readable:
        return f"{call['description']} would revert: {readable}."

    data = getattr(err, "data", None)
    raw = data if _is_hex_payload(data) else message
    if not _is_hex_payload(raw):
        return f"{call['description']} would revert: {err}."

    selector = raw[:10].lower()
    named = _ERROR_SIGNATURES.get(selector)
    detail = (
        f"the contract reverted with {named}"
        if named
        else f"the contract reverted with custom error {selector}, which is not in any "
        f"ABI this package carries"
    )
    if len(raw) > 10:
        detail += f", arguments 0x{raw[10:]}"
    return f"{call['description']} would revert: {detail}."


def _is_hex_payload(value: object) -> TypeGuard[str]:
    """Whether a value is revert data rather than a sentence about it."""
    return isinstance(value, str) and value.startswith("0x") and len(value) >= 10


def preflight(w3: Web3, call: dict, sender: ChecksumAddress) -> None:
    """Simulate one call from `sender`, raising if it reverts.

    Only used in "calls" mode, where nothing else touches the node and a plan
    would otherwise be handed to a smart account unchecked. In "eoa" mode the
    gas estimate already simulates the call, so this would be a second
    identical round trip.
    """
    try:
        w3.eth.call(
            {
                "from": sender,
                "to": call["to"],
                "value": call["value"],
                "data": call["data"],
            }
        )
    except (ContractLogicError, Web3Exception, ValueError) as err:
        raise ToolException(describe_revert(err, call)) from err


def gas_key_of(call: dict) -> str:
    """The key a call's static gas limit is looked up under.

    Defaults to the call's role. Actions set it explicitly, since "action"
    covers transfer, transferFrom, deposit, withdraw and permit, which have
    very different costs.
    """
    return call.get("gas_key") or call["role"]


def make_call(
    contract: Contract,
    fn_name: str,
    args: list,
    *,
    value: int = 0,
    role: str,
    description: str,
    gas_key: str | None = None,
) -> dict:
    """
    Build one account-agnostic call: (to, value, data) plus metadata.

    Pure ABI encoding -- issues no RPC request, so it behaves identically
    whether the caller is an EOA or a smart-contract wallet, and works for an
    account that is not deployed yet.

    `data` stays a hex string rather than bytes so that plans remain
    JSON-serialisable: these are LangChain tool returns and must survive being
    written into an agent transcript.
    """
    try:
        data = contract.encode_abi(abi_element_identifier=fn_name, args=args)
    except (ValueError, MismatchedABI, Web3Exception) as err:
        # MismatchedABI in particular bypasses LangChain's handle_tool_error
        # and would reach the model as a raw stack trace.
        raise ToolException(f"Could not encode {fn_name} call: {err}") from err

    call = {
        "to": Web3.to_checksum_address(contract.address),
        "value": int(value),
        "data": data,
        "role": role,
        "description": description,
    }
    # Only recorded when it differs from the role, to keep the common plan
    # minimal for consumers reading it.
    if gas_key is not None and gas_key != role:
        call["gas_key"] = gas_key
    return call


def build_plan(
    w3: Web3,
    *,
    calls: list[dict],
    from_address: str,
    summary: dict,
    tx_mode: str,
    nonce: int | None = None,
    gas_cfg: GasConfig | None = None,
) -> dict:
    """
    Assemble an execution plan from an ordered list of calls.

    `calls` is always populated. `transactions` is rendered only in "eoa"
    mode; in "calls" mode it stays None and no nonce/gas/fee RPC calls are
    made at all, because a smart-contract wallet's nonce and gas are not an
    EOA's -- see render_eoa.

    Both modes still simulate. "eoa" gets it for free from the gas estimate;
    "calls" pays for one deliberate eth_call, and only when the sender is
    already deployed. Without that, "a plan that is certain to revert is never
    built" would hold for everyone *except* the accounts calls mode exists for
    -- and this package's writes are ERC-721 operations, which revert for a
    contract that cannot answer onERC721Received. An undeployed sender is
    skipped rather than guessed at: it has no code to run, and simulating a
    _safeMint into an address that is empty *today* would pass and then revert
    once the same UserOp deploys it.
    """
    gas_cfg = gas_cfg or GasConfig()
    plan: dict = {
        "calls": calls,
        "transactions": None,
        "gas_estimated": None,
        "chain_id": w3.eth.chain_id,
        "summary": summary,
    }
    if tx_mode == "eoa":
        plan["transactions"], plan["gas_estimated"] = render_eoa(
            w3, calls, from_address, nonce, gas_cfg
        )
    elif gas_cfg.estimate_gas and calls:
        sender = Web3.to_checksum_address(from_address)
        if w3.eth.get_code(sender):
            # Only the first call: a later one may depend on state an earlier
            # one in the same batch has not applied yet, exactly as in gas_for.
            preflight(w3, calls[0], sender)
    return plan


def fee_params(w3: Web3) -> dict:
    """
    EIP-1559 fee fields when the chain's latest block reports a base fee,
    otherwise legacy gasPrice.

    Read once per plan and reused across every transaction in it, so a
    multi-call plan carries one consistent fee snapshot rather than a fresh
    (and possibly inconsistent) one per call.
    """
    latest_block = w3.eth.get_block("latest")
    base_fee = latest_block.get("baseFeePerGas")
    if base_fee is None:
        return {"gasPrice": w3.eth.gas_price}
    max_priority_fee = w3.eth.max_priority_fee
    return {
        "maxFeePerGas": base_fee * 2 + max_priority_fee,
        "maxPriorityFeePerGas": max_priority_fee,
    }


def gas_for(
    w3: Web3,
    call: dict,
    sender: ChecksumAddress,
    *,
    has_pending_prerequisite: bool,
    cfg: GasConfig,
) -> tuple[int, bool]:
    """
    Returns (gas_limit, was_estimated).

    A call whose prerequisite is earlier in this same plan cannot be simulated
    yet -- the state it depends on is not on-chain until that earlier call is
    mined. Fall back to a static limit rather than failing the build. The
    first call in a plan has no such excuse, so its revert is still fatal.

    Concrete case this exists for: on USDT with a standing allowance,
    approve(spender, 100) reverts until approve(spender, 0) is mined.
    Estimating call 2 before call 1 lands is impossible, and the plan must
    still build.
    """
    if not cfg.estimate_gas:
        return cfg.default_for(call), False
    try:
        estimate = w3.eth.estimate_gas(
            {
                "from": sender,
                "to": call["to"],
                "value": call["value"],
                "data": call["data"],
            }
        )
        return int(estimate * cfg.gas_buffer), True
    except (ContractLogicError, Web3Exception, ValueError) as err:
        if has_pending_prerequisite:
            return cfg.default_for(call), False
        raise ToolException(describe_revert(err, call)) from err


def render_eoa(
    w3: Web3,
    calls: list[dict],
    from_address: str,
    nonce: int | None,
    gas_cfg: GasConfig,
) -> tuple[list[dict], list[bool]]:
    """
    Render calls as unsigned, signable EOA transactions with sequential nonces
    and one shared fee snapshot.

    Every field build_transaction would otherwise fetch is supplied here, so
    this function controls exactly which RPC requests are issued.

    Returns `(transactions, gas_estimated)`. Each transaction dict holds
    transaction fields and nothing else, so it can be signed exactly as
    returned -- eth_account rejects any unknown key with `TypeError: Unknown
    kwargs`, and "did this limit come from a live estimate" is not a field an
    Ethereum transaction has. That provenance travels alongside instead, one
    bool per transaction, and reaches the caller as plan["gas_estimated"].
    """
    sender = Web3.to_checksum_address(from_address)
    base_nonce = (
        nonce if nonce is not None else w3.eth.get_transaction_count(sender, "pending")
    )
    fees = fee_params(w3)
    chain_id = w3.eth.chain_id

    txs = []
    estimated_flags = []
    for index, call in enumerate(calls):
        gas, estimated = gas_for(
            w3, call, sender, has_pending_prerequisite=index > 0, cfg=gas_cfg
        )
        txs.append(
            {
                "from": sender,
                "to": call["to"],
                "value": call["value"],
                "data": call["data"],
                "nonce": base_nonce + index,
                "chainId": chain_id,
                "gas": gas,
                **fees,
            }
        )
        estimated_flags.append(estimated)
    return txs, estimated_flags
