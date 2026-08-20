"""
Validation Registry: a named validator's verdict on an agent, 0-100.

The third leg of ERC-8004's trust model, and the one nobody has deployed.
Every address in the upstream table is zero, so this module is opt-in: pass
`validation_registry=` or its tools stay off. It is here because the ABI is
stable, the ERC treats it as a peer of identity and reputation, and somebody
running their own deployment has nowhere else to go.

Where reputation is "what did clients think", validation is "what did this
specific auditor conclude". One request, one validator, one verdict that the
validator may revise.

Four things shape the code below.

  * **`getSummary` has no client-list guard here.** The reputation registry at
    least reverts on an empty `clientAddresses`; this one silently averages
    every validator who ever answered. That is the sybil trap of §8.2 with the
    safety rail removed, so this module applies the same discipline the
    contract does not: `validators` is required, and the unfiltered path is
    named `list_all_validations` and says what it is.
  * **`requestHash` is a primary key, not a checksum.** The contract rejects a
    second request under a hash it has seen (`"exists"`) and never checks it
    against `requestURI`. So it is chosen by the caller, and a collision is a
    silent overwrite of intent rather than a hash mismatch.
  * **A response of 0 is indistinguishable from no response.** The struct has
    `hasResponse`, but `getValidationStatus` does not return it, and a fresh
    request is stored with `response = 0`. So "0/100, failed" and "waiting"
    look identical from the view. Reported as a three-state rather than
    guessed at.
  * **The registry keeps its own identity registry.** Ownership is checked
    against *that* one, which a caller-supplied deployment may not share with
    the toolkit's. Preflights read it rather than assuming.

Framework-agnostic apart from plans.py, as with the other registries.
"""

from __future__ import annotations

from typing import Any

from eth_typing import HexStr
from web3 import Web3

from ..abis import IDENTITY_REGISTRY_ABI
from ..agents import AgentRef, agent_fields, parse_agent_ref
from ..client import ERC8004Error, RegistryClient
from ..plans import ROLE_ACTION, GasConfig, build_plan, make_call

# uint8, and the contract enforces the upper bound. Usable as binary (0 fail /
# 100 pass) or as a spectrum -- the ERC allows both, so this package refuses to
# reinterpret either into the other.
MIN_RESPONSE = 0
MAX_RESPONSE = 100

EMPTY_HASH = b"\x00" * 32
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"

# require() strings from ValidationRegistryUpgradeable.
UNKNOWN_REQUEST = "unknown"
ALREADY_EXISTS = "exists"
NOT_VALIDATOR = "not validator"


class ValidationError(ERC8004Error):
    """A validation call was malformed, or would revert as written."""


class ValidationNotFound(ERC8004Error):
    """No validation request exists under this hash."""


def _revert_text(err: Exception) -> str:
    return " ".join([str(getattr(err, "message", "") or ""), str(err)]).lower()


def _to_bytes32(value: str | bytes | None, name: str) -> bytes:
    if value is None or value == "":
        return EMPTY_HASH
    try:
        raw = value if isinstance(value, bytes) else Web3.to_bytes(hexstr=HexStr(value))
    except (ValueError, TypeError) as err:
        raise ValidationError(
            f"{name} must be 32 bytes of hex: '0x' followed by 64 hex characters. "
            f"Got {value!r}."
        ) from err
    if len(raw) != 32:
        raise ValidationError(f"{name} must be exactly 32 bytes, got {len(raw)}.")
    return raw


def _hex(raw: bytes) -> str:
    return "0x" + bytes(raw).hex()


def derive_request_hash(agent_id: int, validator: str, request_uri: str) -> bytes:
    """A default requestHash, when the caller has no scheme of their own.

    The contract treats this value as a primary key and never compares it to
    `requestURI`, so anything unique works. Deriving it from the three things
    that identify the request keeps it reproducible -- the same caller asking
    the same validator about the same document gets the same key, and the
    duplicate is caught rather than silently becoming a second request.
    """
    return Web3.keccak(text=f"{agent_id}|{Web3.to_checksum_address(validator)}|{request_uri}")


def _resolve_ref(client: RegistryClient, agent: int | str, agent_id) -> AgentRef:
    return parse_agent_ref(
        agent,
        chain_id=client.chain_id,
        identity_registry=client.identity_registry,
        agent_id=agent_id,
    )


def _sender(from_address: str | None, what: str) -> str:
    if not from_address:
        raise ValidationError(
            f"{what} needs the address that will send the transaction. Pass "
            f"from_address, or set it once on the toolkit as from_address=."
        )
    try:
        return Web3.to_checksum_address(from_address)
    except (ValueError, TypeError) as err:
        raise ValidationError(f"{from_address!r} is not a valid Ethereum address.") from err


def bound_identity_registry(client: RegistryClient) -> tuple[str | None, list[str]]:
    """The identity registry this validation deployment actually checks against.

    Read, not assumed. The validation registry address is caller-supplied by
    necessity, and a deployment wired to a different identity registry would
    check ownership against different agents entirely -- so agent 412 in a
    request would mean somebody else's agent 412.
    """
    try:
        bound = Web3.to_checksum_address(
            client.validation.functions.getIdentityRegistry().call()
        )
    except ERC8004Error:
        raise
    except Exception:
        return None, [
            "Could not read getIdentityRegistry() from the validation registry, so "
            "there is no way to confirm it checks agent ownership against the same "
            "identity registry this toolkit reads agents from."
        ]
    if bound.lower() != client.identity_registry.lower():
        return bound, [
            f"This validation registry is bound to identity registry {bound}, not the "
            f"{client.identity_registry} this toolkit reads agents from. Agent ids "
            f"here refer to that registry's agents, so they may describe entirely "
            f"different parties. Ownership checks use {bound} too."
        ]
    return bound, []


# ---- reads ----


def get_validation_status(client: RegistryClient, request_hash: str | bytes) -> dict[str, Any]:
    """One validation request and whatever verdict it has attracted.

    `has_response` is three-state on purpose. The contract stores a
    `hasResponse` flag but `getValidationStatus` does not return it, and a
    fresh request is stored with `response = 0` -- so a validator who scored an
    agent 0 with no tag and no document is byte-identical to one who has not
    answered. `true` when something in the record proves an answer, `null` when
    the two states cannot be told apart. Never a guess.

    Raises:
        ValidationNotFound: If no request exists under this hash.
    """
    raw = _to_bytes32(request_hash, "request_hash")
    try:
        validator, agent_id, response, response_hash, tag, last_update = (
            client.validation.functions.getValidationStatus(raw).call()
        )
    except ERC8004Error:
        raise
    except Exception as err:
        if UNKNOWN_REQUEST in _revert_text(err):
            raise ValidationNotFound(
                f"No validation request exists under {_hex(raw)} on this registry. "
                f"The hash is chosen by whoever made the request, so check it came "
                f"from the same deployment -- get_agent_validations lists an agent's."
            ) from err
        raise

    response = int(response)
    tag = tag or ""
    answered = response != 0 or bytes(response_hash) != EMPTY_HASH or tag != ""

    warnings: list[str] = []
    if not answered:
        warnings.append(
            "This record is indistinguishable from an unanswered request: the "
            "response is 0, with no tag and no document. It could equally be a "
            "validator's verdict of 0 out of 100. The registry's view does not "
            "expose the flag that would tell them apart -- the ValidationResponse "
            "event does, if you can scan logs."
        )
    return {
        "request_hash": _hex(raw),
        "validator": Web3.to_checksum_address(validator),
        "agent_id": int(agent_id),
        "chain_id": client.chain_id,
        "response": response,
        "has_response": True if answered else None,
        "response_hash": _hex(response_hash) if bytes(response_hash) != EMPTY_HASH else None,
        "tag": tag or None,
        "last_update": int(last_update),
        "warnings": warnings,
    }


def get_agent_validations(
    client: RegistryClient, agent: int | str, *, agent_id: int | str | None = None
) -> dict[str, Any]:
    """Every validation request ever made about an agent, as request hashes.

    Requests, not verdicts: a hash here may have no answer. Pass each to
    get_validation_status. Anyone who owns or operates the agent can add to
    this list, and they choose the validator, so its length is not a quality
    signal.
    """
    ref = _resolve_ref(client, agent, agent_id)
    hashes = client.validation.functions.getAgentValidations(ref.agent_id).call()
    _, warnings = bound_identity_registry(client)
    return agent_fields(
        ref,
        {
            "request_hashes": [_hex(h) for h in hashes],
            "count": len(hashes),
            "warnings": warnings
            + [
                "These are requests, not results. The agent's own operator chooses "
                "which validators to ask, so a long list means somebody asked often, "
                "not that anybody approved."
            ],
        },
    )


def get_validator_requests(client: RegistryClient, validator: str) -> dict[str, Any]:
    """Every request assigned to one validator, as request hashes."""
    address = Web3.to_checksum_address(validator)
    hashes = client.validation.functions.getValidatorRequests(address).call()
    return {
        "validator": address,
        "chain_id": client.chain_id,
        "request_hashes": [_hex(h) for h in hashes],
        "count": len(hashes),
    }


def _summary(
    client: RegistryClient,
    ref: AgentRef,
    validators: list[str],
    tag: str | None,
    extra_warnings: list[str],
) -> dict[str, Any]:
    count, average = client.validation.functions.getSummary(
        ref.agent_id, validators, tag or ""
    ).call()
    count, average = int(count), int(average)

    warnings = list(extra_warnings)
    if count:
        warnings.append(
            "The registry truncates this average to a whole number, and it counts "
            "only requests that have a response."
        )
    else:
        warnings.append(
            "No answered validation matched. That is an absence of verdicts, not a "
            "verdict of 0 -- the two are the same number here."
        )
    return agent_fields(
        ref,
        {
            "count": count,
            "average_response": average if count else None,
            "validators_queried": validators or None,
            "filtered_by_validator": bool(validators),
            "tag": tag or None,
            "scale": f"{MIN_RESPONSE}-{MAX_RESPONSE}",
            "warnings": warnings,
        },
    )


def get_validation_summary(
    client: RegistryClient,
    agent: int | str,
    validators: list[str],
    *,
    tag: str | None = None,
    max_validators: int = 200,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """The average verdict on an agent, from validators the caller names.

    `validators` is required. The contract does not require it -- an empty list
    means "everyone who answered" -- but an average over validators nobody
    chose is worth exactly as much as the cheapest validator willing to say
    yes, and the agent's own operator picks who gets asked.

    Raises:
        ValidationError: If no validators are named, or too many are.
    """
    ref = _resolve_ref(client, agent, agent_id)
    if not validators:
        raise ValidationError(
            "This read needs an explicit list of validator addresses. The agent's own "
            "owner chooses which validators to ask, so an unfiltered average measures "
            "who they picked, not how good the agent is. Call get_agent_validations "
            "and get_validation_status to see who has actually answered, decide which "
            "of them you trust, and pass those. Use list_all_validations if you accept "
            "that exposure deliberately."
        )
    seen: dict[str, str] = {}
    for entry in validators:
        try:
            address = Web3.to_checksum_address(entry)
        except (ValueError, TypeError) as err:
            raise ValidationError(f"{entry!r} is not a valid Ethereum address.") from err
        seen.setdefault(address, address)
    chosen = list(seen)
    if len(chosen) > max_validators:
        raise ValidationError(
            f"{len(chosen)} validators is more than max_validators={max_validators}. "
            f"getSummary walks every request ever made about this agent and scans the "
            f"validator list for each, inside a gas-metered eth_call."
        )

    _, pairing = bound_identity_registry(client)
    warnings = pairing[:]
    if len(chosen) < len(validators):
        warnings.append(
            f"{len(validators) - len(chosen)} duplicate validator address(es) were "
            f"removed; the registry would have matched each request against them "
            f"repeatedly for no effect."
        )
    return _summary(client, ref, chosen, tag, warnings)


def list_all_validations(
    client: RegistryClient,
    agent: int | str,
    *,
    tag: str | None = None,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """Every answered validation on an agent, from every validator.

    The unfiltered path, named for what it is. Unlike the reputation registry,
    nothing on-chain stops this, which is exactly why it is a separate tool
    with a warning rather than a default.
    """
    ref = _resolve_ref(client, agent, agent_id)
    _, pairing = bound_identity_registry(client)
    return _summary(
        client,
        ref,
        [],
        tag,
        pairing
        + [
            "This is unfiltered: it averages every validator who has answered, and "
            "the agent's own owner chose which validators were asked in the first "
            "place. Nothing prevents asking a hundred agreeable ones. Use it to find "
            "validators, then read again with get_validation_summary naming those you "
            "have a reason to trust."
        ],
    )


# ---- writes ----


def request_validation(
    client: RegistryClient,
    agent: int | str,
    validator: str,
    request_uri: str,
    *,
    request_hash: str | bytes | None = None,
    from_address: str | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
    agent_id: int | str | None = None,
) -> dict:
    """Build a plan asking one validator to validate an agent.

    Only the agent's owner or an approved operator may ask, and the check runs
    against the identity registry *this validation deployment* is wired to,
    which is not necessarily the toolkit's.

    Raises:
        ValidationError: On a zero validator, an empty URI, or a requestHash
            already in use.
        NotAuthorized: If the sender cannot act on this agent.
    """
    from .identity import NotAuthorized

    ref = _resolve_ref(client, agent, agent_id)
    sender = _sender(from_address, "request_validation")
    try:
        validator_address = Web3.to_checksum_address(validator)
    except (ValueError, TypeError) as err:
        raise ValidationError(f"{validator!r} is not a valid Ethereum address.") from err
    if int(validator_address, 16) == 0:
        raise ValidationError(
            "The zero address cannot be a validator -- the registry rejects it with "
            "'bad validator'."
        )
    if not (request_uri or "").strip():
        raise ValidationError(
            "request_uri cannot be empty. It is where the validator finds what it is "
            "being asked to check."
        )

    raw = (
        _to_bytes32(request_hash, "request_hash")
        if request_hash is not None
        else derive_request_hash(ref.agent_id, validator_address, request_uri)
    )
    if raw == EMPTY_HASH:
        raise ValidationError(
            "request_hash cannot be zero: the registry uses it as the primary key and "
            "treats a zero validator slot as 'no such request'."
        )

    # The hash is a primary key the contract will not overwrite, so a
    # collision means somebody else's request wins and this one silently
    # never existed.
    try:
        existing = get_validation_status(client, raw)
    except ValidationNotFound:
        existing = None
    if existing is not None:
        raise ValidationError(
            f"A validation request already exists under {_hex(raw)}, for agent "
            f"{existing['agent_id']} and validator {existing['validator']}. The "
            f"registry uses this as a primary key and rejects a second one with "
            f"'exists'. Pass a distinct request_hash if you mean a new request."
        )

    bound, pairing = bound_identity_registry(client)
    # Authorisation is checked by the registry against its own identity
    # registry, so preflight against that one rather than the toolkit's.
    authority = (
        client.identity
        if bound is None or bound.lower() == client.identity_registry.lower()
        else client.w3.eth.contract(
            address=Web3.to_checksum_address(bound), abi=IDENTITY_REGISTRY_ABI
        )
    )
    try:
        allowed = authority.functions.isAuthorizedOrOwner(sender, ref.agent_id).call()
    except ERC8004Error:
        raise
    except Exception as err:
        from ..client import is_nonexistent_token

        if is_nonexistent_token(err):
            raise client.missing_agent(ref.agent_id) from err
        raise
    if not allowed:
        raise NotAuthorized(
            f"{sender} cannot request validation for agent {ref.agent_id}. Only the "
            f"agent's owner or an operator they approved may ask, and this sender is "
            f"neither."
        )

    call = make_call(
        client.validation,
        "validationRequest",
        [validator_address, ref.agent_id, request_uri, raw],
        role=ROLE_ACTION,
        description=(f"Ask {validator_address} to validate agent {ref.agent_id}"),
        gas_key="validation_request",
    )
    summary = agent_fields(
        ref,
        {
            "action": "request_validation",
            "from": sender,
            "validator": validator_address,
            "request_uri": request_uri,
            "request_hash": _hex(raw),
            "warnings": pairing
            + [
                f"Keep {_hex(raw)}: it is the only handle on this request. The "
                f"registry indexes by it and get_validation_status needs it.",
                f"Naming {validator_address} does not make it a validator anybody "
                f"else trusts. A verdict is worth what its author is worth, and this "
                f"request is made by the agent's own side.",
            ],
        },
    )
    return build_plan(
        client.w3,
        calls=[call],
        from_address=sender,
        summary=summary,
        tx_mode=tx_mode,
        nonce=nonce,
        gas_cfg=gas_cfg,
    )


def submit_validation_response(
    client: RegistryClient,
    request_hash: str | bytes,
    response: int,
    *,
    response_uri: str | None = None,
    response_hash: str | bytes | None = None,
    tag: str | None = None,
    from_address: str | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
) -> dict:
    """Build a plan recording a validator's verdict on a request.

    Only the validator named in the request may answer, and it may answer more
    than once: the contract overwrites the stored verdict each time, which is
    how progressive finality works here. There is no history in storage -- only
    the events keep one.

    Raises:
        ValidationError: If the response is outside 0-100, or the sender is not
            the named validator.
        ValidationNotFound: If no request exists under this hash.
    """
    raw = _to_bytes32(request_hash, "request_hash")
    sender = _sender(from_address, "submit_validation_response")
    if isinstance(response, bool) or not isinstance(response, int):
        raise ValidationError(
            f"response must be a whole number from {MIN_RESPONSE} to {MAX_RESPONSE}, "
            f"not {type(response).__name__}."
        )
    if not MIN_RESPONSE <= response <= MAX_RESPONSE:
        raise ValidationError(
            f"response must be between {MIN_RESPONSE} and {MAX_RESPONSE}, got "
            f"{response}. The registry stores it as a uint8 and rejects anything "
            f"above {MAX_RESPONSE}. Use it as a pass/fail ({MIN_RESPONSE} or "
            f"{MAX_RESPONSE}) or as a score -- readers cannot tell which you meant, "
            f"so say so in the tag."
        )

    existing = get_validation_status(client, raw)
    if existing["validator"] != sender:
        raise ValidationError(
            f"Only {existing['validator']} may answer request {_hex(raw)}, and this "
            f"would be sent from {sender}. The validator is fixed when the request is "
            f"made and cannot be reassigned."
        )
    hash_bytes = _to_bytes32(response_hash, "response_hash")

    warnings: list[str] = []
    if existing["has_response"]:
        warnings.append(
            f"This request already carries a response of {existing['response']}. "
            f"Answering again overwrites it -- the registry keeps no history, only "
            f"the events do."
        )
    if response in (MIN_RESPONSE, MAX_RESPONSE):
        warnings.append(
            f"A response of {response} reads as pass/fail to some consumers and as a "
            f"score of {response} out of {MAX_RESPONSE} to others. The tag is the only "
            f"place to say which you mean."
        )
    if response == MIN_RESPONSE and not tag and hash_bytes == EMPTY_HASH:
        warnings.append(
            "A response of 0 with no tag and no document is stored identically to a "
            "request nobody has answered, so readers cannot tell this verdict from "
            "silence. Set a tag."
        )

    call = make_call(
        client.validation,
        "validationResponse",
        [raw, response, response_uri or "", hash_bytes, tag or ""],
        role=ROLE_ACTION,
        description=(
            f"Record a validation response of {response}/{MAX_RESPONSE} for agent "
            f"{existing['agent_id']}"
        ),
        gas_key="validation_response",
    )
    summary = {
        "action": "submit_validation_response",
        "request_hash": _hex(raw),
        "agent_id": existing["agent_id"],
        "chain_id": client.chain_id,
        "from": sender,
        "validator": existing["validator"],
        "response": response,
        "scale": f"{MIN_RESPONSE}-{MAX_RESPONSE}",
        "response_uri": response_uri or None,
        "response_hash": _hex(hash_bytes) if hash_bytes != EMPTY_HASH else None,
        "tag": tag or None,
        "replaces_response": existing["response"] if existing["has_response"] else None,
        "warnings": warnings,
    }
    return build_plan(
        client.w3,
        calls=[call],
        from_address=sender,
        summary=summary,
        tx_mode=tx_mode,
        nonce=nonce,
        gas_cfg=gas_cfg,
    )
