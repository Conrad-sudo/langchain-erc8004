"""
Reputation Registry reads: who vouched for an agent, and by how much.

Feedback here is a signed fixed-point number plus two free-form tags, written
by one address about one agent. The registry stores it and nothing else -- it
does not weight, rank, or judge. Everything that looks like a "score" is
arithmetic somebody chose to do afterwards, so this module's job is to hand
back *attributed* signals and refuse to launder them into an unattributed one.

Three properties shape every function below:

  * **The reviewer is never dropped.** Sybil inflation is the expected attack
    (ERC-8004 Security Considerations), and the intended defence is filtering
    by reviewer. So `clients` is required on the filtered reads, every entry
    carries the address that wrote it, and the unfiltered path is named
    `list_all_feedback` and says in its own result that it is sybil-exposed.
    There is deliberately no `get_agent_score(agent_id)`.
  * **Tags are not comparable.** `starred` is 0-100 quality, `responseTime` is
    milliseconds, `uptime` is a percentage with two decimals. Averaging across
    them produces a number with no meaning, so a mixed-tag result says so.
  * **The views are unbounded loops.** `getSummary`, `readAllFeedback` and
    `getResponseCount` iterate every feedback index of every client in scope,
    inside an `eth_call` that is still gas-metered. Client lists are deduped,
    capped, and chunked before they reach the node.

Values are exposed three ways: the raw `value`/`value_decimals` a contract
sees, and a `human_value` **string** built with `Decimal`. Never a binary
float -- 87.6 is not representable in one, and these are exact fixed-point
quantities that a model may well read back out and act on.

The write bodies return execution plans and never broadcast; they build on
plans.py, which is the one shared module that already reaches for LangChain's
ToolException. Everything else here is framework-agnostic, and toolkit.py is
what turns these into tools.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from eth_typing import HexStr
from web3 import Web3
from web3.exceptions import BadFunctionCallOutput

from ..agents import AgentRef, agent_fields, format_agent_ref, parse_agent_ref
from ..client import ERC8004Error, RegistryClient, is_nonexistent_token
from ..plans import ROLE_ACTION, GasConfig, build_plan, make_call

# uint64 feedbackIndex is 1-indexed: index 0 is never a feedback entry. In
# getResponseCount it is the "every index for this client" wildcard, and
# address(0) is the "every client" wildcard, so a 0 passed by accident does not
# error -- it silently answers a different question. Hence the validation.
FIRST_INDEX = 1
ALL_INDEXES = 0
ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"

# getSummary normalises every value to 18 decimals before averaging.
WAD_DECIMALS = 18

# require() strings from ReputationRegistryUpgradeable, matched to turn a
# revert into advice. These are Error(string) reverts, so web3 does decode
# them -- unlike the custom errors in identity.py, which arrive as raw hex.
INDEX_OUT_OF_BOUNDS = "index out of bounds"
INDEX_MUST_BE_POSITIVE = "index must be > 0"


class FeedbackQueryError(ERC8004Error):
    """A feedback query was malformed, or would be unsafe to send as written."""


@dataclass(frozen=True)
class ReputationConfig:
    """Limits and defaults for the unbounded reputation views (§11.8, §8.2).

    Attributes:
        client_allowlist: Reviewers to use when a filtered read is called
            without an explicit `clients` list. This is how a real deployment
            should be configured: decide once whose word counts, then let the
            model query freely. None means every filtered read must name its
            reviewers.
        max_clients: Refuse a query wider than this before spending an RPC
            call on it. A node's `eth_call` gas cap is a worse error than ours
            and arrives thirty seconds later.
        chunk_size: Reviewers per `readAllFeedback` call. The view is
            O(clients x feedback), so the batch bounds one call's work; results
            are concatenated in Python.
        max_listed_clients: Cap on how many reviewer addresses a listing
            returns. The full count is always reported -- only the array is
            trimmed, because a thousand addresses in a model's context are
            neither readable nor useful.
    """

    client_allowlist: tuple[str, ...] | None = None
    max_clients: int = 200
    chunk_size: int = 25
    max_listed_clients: int = 100


#: The defaults, as one shared instance. Frozen, so sharing it is safe, and
#: ruff's B008 rules out constructing it in a signature.
DEFAULT_CONFIG = ReputationConfig()


@dataclass(frozen=True)
class ClientSet:
    """A caller's reviewer list, normalised for sending."""

    addresses: list[str]
    warnings: list[str] = field(default_factory=list)
    from_allowlist: bool = False


# ---- values ----


def to_decimal(value: int, value_decimals: int) -> Decimal:
    """The human quantity as an exact Decimal: `value / 10**value_decimals`.

    `Decimal` rather than `float` throughout, and this is not pedantry: a
    `starred` value of 876 with 1 decimal is exactly 87.6, which no binary
    float holds. aggregate.py builds on this, so every mean and median in the
    package traces back to exact arithmetic.
    """
    return Decimal(value).scaleb(-value_decimals)


def format_decimal(value: Decimal) -> str:
    """A Decimal as plain digits, never scientific notation.

    Formatted with `:f` on purpose. Decimal renders 1e-18 as "1E-18" by
    default, which a model reading the result back is far more likely to
    mangle than a run of zeros. Every number this package shows goes through
    here, so the presentation cannot drift between modules.
    """
    return f"{value:f}"


def human_value(value: int, value_decimals: int) -> str:
    """The human quantity as a plain-digits string."""
    return format_decimal(to_decimal(value, value_decimals))


def _truncate_toward_zero(numerator: int, denominator: int) -> int:
    """Integer division the way Solidity does it.

    Python's `//` floors, so -7 // 2 is -4; Solidity truncates toward zero and
    gives -3. Every negative average would be off by one if this used `//`,
    and negative feedback values are entirely legal.
    """
    quotient = abs(numerator) // abs(denominator)
    return -quotient if (numerator < 0) != (denominator < 0) else quotient


def summarise_like_chain(entries: Sequence[dict[str, Any]]) -> tuple[int, int, int]:
    """Reproduce `getSummary`'s arithmetic exactly, over entries read locally.

    Returns `(count, summary_value, summary_value_decimals)`.

    Needed because `getSummary` cannot be chunked: averaging a set of averages
    that have each already been truncated does not give the average of the
    whole. Recomputing from `readAllFeedback` entries does, because the two
    views iterate the same entries under the same filters -- both skip revoked
    feedback, both match tags by exact string.

    Two details that are easy to get wrong and are load-bearing:

      * The mode is the **lowest** `valueDecimals` among those tied for most
        frequent. The contract's loop runs 0..18 and takes strictly-greater,
        so a tie never displaces the earlier one.
      * Division truncates toward zero, not down. See _truncate_toward_zero.
    """
    live = [entry for entry in entries if not entry["is_revoked"]]
    count = len(live)
    if count == 0:
        return 0, 0, 0

    total_wad = 0
    frequency: dict[int, int] = {}
    for entry in live:
        decimals = entry["value_decimals"]
        total_wad += entry["value"] * 10 ** (WAD_DECIMALS - decimals)
        frequency[decimals] = frequency.get(decimals, 0) + 1

    most = max(frequency.values())
    mode = min(decimals for decimals, seen in frequency.items() if seen == most)

    average_wad = _truncate_toward_zero(total_wad, count)
    summary = _truncate_toward_zero(average_wad, 10 ** (WAD_DECIMALS - mode))
    return count, summary, mode


# ---- client lists ----


def _chunks(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def normalise_clients(
    clients: Iterable[str] | None,
    config: ReputationConfig,
    *,
    required: bool,
) -> ClientSet:
    """Checksum, dedupe and bounds-check a reviewer list before it is sent.

    Deduplication is a correctness fix, not tidiness. `getSummary` and
    `readAllFeedback` iterate the array they are given without deduping it, so
    passing the same reviewer three times counts their feedback three times and
    triples its weight in the average. That is the sybil attack the reviewer
    filter exists to stop, reintroduced by a caller's mistake.

    Raises:
        FeedbackQueryError: If a filtered read has no reviewers to use, if an
            address is malformed, or if the list is wider than max_clients.
    """
    warnings: list[str] = []
    from_allowlist = False

    supplied = list(clients) if clients is not None else []
    if not supplied and config.client_allowlist:
        supplied = list(config.client_allowlist)
        from_allowlist = True

    if not supplied:
        if not required:
            return ClientSet([], warnings, from_allowlist)
        raise FeedbackQueryError(
            "This read needs an explicit list of reviewer addresses. Anyone can "
            "register an agent and leave it glowing feedback from addresses they "
            "control, so an unfiltered average is not evidence of anything. Call "
            "get_feedback_clients to see who has reviewed this agent, decide which "
            "of them you have reason to trust, and pass those. If you accept that "
            "exposure deliberately, use list_all_feedback, which says so in its "
            "result."
        )

    seen: dict[str, str] = {}
    for entry in supplied:
        try:
            address = Web3.to_checksum_address(entry)
        except (ValueError, TypeError) as err:
            raise FeedbackQueryError(
                f"{entry!r} is not a valid Ethereum address. Reviewer addresses "
                f"must be 20-byte hex, e.g. '0x1234...abcd'."
            ) from err
        seen.setdefault(address, address)

    addresses = list(seen)
    duplicates = len(supplied) - len(addresses)
    if duplicates:
        warnings.append(
            f"{duplicates} duplicate reviewer address(es) were removed. The registry "
            f"iterates the list as given, so a repeated reviewer would have counted "
            f"that many times toward the result."
        )

    if len(addresses) > config.max_clients:
        raise FeedbackQueryError(
            f"{len(addresses)} reviewers is more than max_clients={config.max_clients}. "
            f"These registry views loop over every feedback entry of every reviewer "
            f"inside a single eth_call, which is gas-metered, so a list this wide "
            f"tends to time out rather than answer. Narrow it to the reviewers whose "
            f"opinion you actually weight, or raise max_clients on the toolkit if you "
            f"are on an endpoint that can take it."
        )
    return ClientSet(addresses, warnings, from_allowlist)


# ---- shared shapes ----


def _resolve_ref(client: RegistryClient, agent: int | str, agent_id) -> AgentRef:
    return parse_agent_ref(
        agent,
        chain_id=client.chain_id,
        identity_registry=client.identity_registry,
        agent_id=agent_id,
    )


def _entry(
    reviewer: str,
    index: int,
    value: int,
    value_decimals: int,
    tag1: str,
    tag2: str,
    is_revoked: bool,
) -> dict[str, Any]:
    """One feedback entry, always carrying who wrote it."""
    return {
        "client": Web3.to_checksum_address(reviewer),
        "index": int(index),
        "value": int(value),
        "value_decimals": int(value_decimals),
        "human_value": human_value(int(value), int(value_decimals)),
        "tag1": tag1,
        "tag2": tag2,
        "is_revoked": bool(is_revoked),
    }


def _revert_text(err: Exception) -> str:
    """The require() string from a revert, lowercased, or "" if there is none."""
    parts = [str(getattr(err, "message", "") or ""), str(err)]
    return " ".join(parts).lower()


def _tag_warnings(entries: Sequence[dict[str, Any]], tag1: str | None) -> list[str]:
    """Warn when a result mixes tag1 values, because their scales are unrelated.

    Cheap: computed from entries already in hand, no extra call. Worth doing
    because "the average of this agent's feedback" is the obvious next thing a
    model does with a list, and doing it across `responseTime` in milliseconds
    and `starred` out of 100 yields a confident, meaningless number.
    """
    if tag1:
        return []
    distinct = sorted({entry["tag1"] for entry in entries if entry["tag1"]})
    if len(distinct) < 2:
        return []
    return [
        f"These entries mix {len(distinct)} different tag1 values "
        f"({', '.join(repr(tag) for tag in distinct)}). Tags carry the meaning and "
        f"the scale -- 'starred' is 0-100, 'responseTime' is milliseconds -- so they "
        f"are not comparable and must not be averaged together. Pass tag1 to filter."
    ]


def _empty_result_note(agent_id: int) -> str:
    return (
        f"No feedback was found. Note the Reputation Registry does not check that an "
        f"agent exists, so this is not evidence that agent {agent_id} is registered -- "
        f"use agent_exists for that."
    )


# ---- reads ----


def get_feedback_clients(
    client: RegistryClient,
    agent: int | str,
    *,
    config: ReputationConfig = DEFAULT_CONFIG,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """Every address that has ever left feedback on this agent.

    The input to a reviewer-trust decision, and therefore the first call in any
    honest reputation read: you cannot filter by reviewer until you know who
    the reviewers are. Deduped on-chain, so each address appears once.

    The array is truncated at `max_listed_clients`; `total_count` is not.
    """
    ref = _resolve_ref(client, agent, agent_id)
    addresses = client.reputation.functions.getClients(ref.agent_id).call()
    everyone = [Web3.to_checksum_address(address) for address in addresses]

    listed = everyone[: config.max_listed_clients]
    warnings: list[str] = []
    if len(listed) < len(everyone):
        warnings.append(
            f"Showing the first {len(listed)} of {len(everyone)} reviewers. The count "
            f"is complete; the list is not."
        )
    if not everyone:
        warnings.append(_empty_result_note(ref.agent_id))

    return agent_fields(
        ref,
        {
            "clients": listed,
            "total_count": len(everyone),
            "truncated": len(listed) < len(everyone),
            "warnings": warnings,
        },
    )


def get_last_feedback_index(
    client: RegistryClient,
    agent: int | str,
    reviewer: str,
    *,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """How many feedback entries one reviewer has written about one agent.

    Indexes are 1-based and dense, so the answer doubles as the valid range for
    read_feedback: 1..last_index. Zero means this reviewer has never written
    about this agent -- it is not an index.
    """
    ref = _resolve_ref(client, agent, agent_id)
    address = Web3.to_checksum_address(reviewer)
    last = int(client.reputation.functions.getLastIndex(ref.agent_id, address).call())
    return agent_fields(
        ref,
        {
            "client": address,
            "last_index": last,
            "has_feedback": last > 0,
            "valid_indexes": f"{FIRST_INDEX}..{last}" if last else None,
        },
    )


def read_feedback(
    client: RegistryClient,
    agent: int | str,
    reviewer: str,
    index: int,
    *,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """One feedback entry, by reviewer and 1-based index.

    Raises:
        FeedbackQueryError: If the index is not 1-based, or is past the last
            entry this reviewer wrote. The out-of-range message costs one extra
            call to getLastIndex, spent only on the failure path, because
            "index 4 is out of range, this reviewer has written 2" is
            actionable and "execution reverted" is not.
    """
    ref = _resolve_ref(client, agent, agent_id)
    address = Web3.to_checksum_address(reviewer)
    if index < FIRST_INDEX:
        raise FeedbackQueryError(
            f"Feedback indexes start at {FIRST_INDEX}, so {index} is not one. Index 0 "
            f"is a wildcard meaning 'every entry' elsewhere in this registry, never "
            f"the first entry."
        )

    try:
        value, decimals, tag1, tag2, revoked = client.reputation.functions.readFeedback(
            ref.agent_id, address, index
        ).call()
    except Exception as err:
        text = _revert_text(err)
        if INDEX_OUT_OF_BOUNDS in text or INDEX_MUST_BE_POSITIVE in text:
            last = int(client.reputation.functions.getLastIndex(ref.agent_id, address).call())
            if last == 0:
                raise FeedbackQueryError(
                    f"{address} has never left feedback on agent {ref.agent_id}, so "
                    f"there is no entry {index} to read."
                ) from err
            raise FeedbackQueryError(
                f"Index {index} is out of range: {address} has left {last} feedback "
                f"entr{'y' if last == 1 else 'ies'} on agent {ref.agent_id}, so valid "
                f"indexes are {FIRST_INDEX}..{last}."
            ) from err
        raise

    return agent_fields(
        ref, {"feedback": _entry(address, index, value, decimals, tag1, tag2, revoked)}
    )


def fetch_feedback_entries(
    client: RegistryClient,
    ref: AgentRef,
    addresses: Sequence[str],
    tag1: str,
    tag2: str,
    include_revoked: bool,
    chunk_size: int,
) -> tuple[list[dict[str, Any]], int]:
    """readAllFeedback over a client list, chunked. Returns (entries, calls).

    Public because aggregate.py reads the same entries for its own arithmetic;
    keeping one fetch path means the two cannot drift on filtering or chunking.
    """
    # An empty list is the contract's "every client" wildcard, so it must be
    # sent as exactly one call rather than zero chunks.
    batches: list[Sequence[str]] = list(_chunks(addresses, chunk_size)) if addresses else [[]]
    entries: list[dict[str, Any]] = []
    for batch in batches:
        (
            clients,
            indexes,
            values,
            decimals,
            tag1s,
            tag2s,
            revoked,
        ) = client.reputation.functions.readAllFeedback(
            ref.agent_id, list(batch), tag1, tag2, include_revoked
        ).call()
        entries.extend(
            _entry(*row)
            for row in zip(
                clients, indexes, values, decimals, tag1s, tag2s, revoked, strict=True
            )
        )
    return entries, len(batches)


def _feedback_result(
    ref: AgentRef,
    entries: list[dict[str, Any]],
    *,
    clients_queried: list[str] | None,
    tag1: str | None,
    tag2: str | None,
    include_revoked: bool,
    calls: int,
    warnings: list[str],
) -> dict[str, Any]:
    reviewers = sorted({entry["client"] for entry in entries})
    warnings = warnings + _tag_warnings(entries, tag1)
    if not entries:
        warnings.append(_empty_result_note(ref.agent_id))
    return agent_fields(
        ref,
        {
            "count": len(entries),
            "feedback": entries,
            "distinct_clients": len(reviewers),
            "clients_queried": clients_queried,
            "filtered_by_client": clients_queried is not None,
            "distinct_tags": sorted({entry["tag1"] for entry in entries if entry["tag1"]}),
            "tag1": tag1 or None,
            "tag2": tag2 or None,
            "include_revoked": include_revoked,
            "rpc_calls": calls,
            "warnings": warnings,
        },
    )


def get_agent_feedback(
    client: RegistryClient,
    agent: int | str,
    clients: Iterable[str] | None = None,
    *,
    tag1: str | None = None,
    tag2: str | None = None,
    include_revoked: bool = False,
    config: ReputationConfig = DEFAULT_CONFIG,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """Feedback on an agent, restricted to reviewers the caller names.

    The read to reach for. `clients` is required -- supplied per call, or once
    on the toolkit as `client_allowlist` -- because a reputation number nobody
    can attribute is not evidence. Every entry carries its reviewer.

    Raises:
        FeedbackQueryError: If no reviewers are available, or too many are.
    """
    ref = _resolve_ref(client, agent, agent_id)
    chosen = normalise_clients(clients, config, required=True)
    entries, calls = fetch_feedback_entries(
        client,
        ref,
        chosen.addresses,
        tag1 or "",
        tag2 or "",
        include_revoked,
        config.chunk_size,
    )
    warnings = list(chosen.warnings)
    if chosen.from_allowlist:
        warnings.append(
            f"No reviewers were named, so the toolkit's client_allowlist was used "
            f"({len(chosen.addresses)} address(es))."
        )
    return _feedback_result(
        ref,
        entries,
        clients_queried=chosen.addresses,
        tag1=tag1,
        tag2=tag2,
        include_revoked=include_revoked,
        calls=calls,
        warnings=warnings,
    )


def list_all_feedback(
    client: RegistryClient,
    agent: int | str,
    *,
    tag1: str | None = None,
    tag2: str | None = None,
    include_revoked: bool = False,
    config: ReputationConfig = DEFAULT_CONFIG,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """Every feedback entry on an agent, from every address that ever wrote one.

    The unfiltered path, named for what it is. `readAllFeedback` treats an
    empty client list as "everyone", which is exactly the fallback that makes
    a naive wrapper dangerous -- so this exists, it is separate, and its result
    carries `filtered_by_client: false` and a warning that says why that
    matters.

    Legitimate uses: seeing the shape of an agent's history, or choosing
    reviewers to then filter by. Not a basis for a trust decision.
    """
    ref = _resolve_ref(client, agent, agent_id)
    entries, calls = fetch_feedback_entries(
        client, ref, [], tag1 or "", tag2 or "", include_revoked, config.chunk_size
    )
    warnings = [
        "This is unfiltered: it includes every address that has ever left feedback "
        "on this agent, including any the agent's own operator controls. Registering "
        "an agent and reviewing it from a hundred fresh addresses costs almost "
        "nothing, so counts and averages over this set are not evidence of quality. "
        "Use it to find reviewers, then read again with get_agent_feedback naming "
        "the ones you have a reason to trust."
    ]
    return _feedback_result(
        ref,
        entries,
        clients_queried=None,
        tag1=tag1,
        tag2=tag2,
        include_revoked=include_revoked,
        calls=calls,
        warnings=warnings,
    )


def get_feedback_summary(
    client: RegistryClient,
    agent: int | str,
    clients: Iterable[str] | None = None,
    *,
    tag1: str | None = None,
    tag2: str | None = None,
    config: ReputationConfig = DEFAULT_CONFIG,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """The registry's own average over named reviewers -- count and value.

    A passthrough to `getSummary`, kept so a caller can see the exact number an
    on-chain consumer would. It is not the most accurate average available:
    the contract normalises to 18 decimals, averages, then truncates to the
    most common `valueDecimals` in the matching set, so a set of whole-number
    `starred` ratings averaging 87.6 reports 87. Use aggregate_feedback when
    you want the fraction.

    Above `chunk_size` reviewers the summary is recomputed locally from
    `readAllFeedback` instead, because the call cannot be split and merged: an
    average of already-truncated averages is not the average. The local path
    replays the contract's arithmetic exactly, so the number is the same one; a
    `source` field says which path ran.

    Revoked feedback is always excluded -- `getSummary` has no option for it.

    Raises:
        FeedbackQueryError: If no reviewers are available, or too many are.
    """
    ref = _resolve_ref(client, agent, agent_id)
    chosen = normalise_clients(clients, config, required=True)
    warnings = list(chosen.warnings)
    if chosen.from_allowlist:
        warnings.append(
            f"No reviewers were named, so the toolkit's client_allowlist was used "
            f"({len(chosen.addresses)} address(es))."
        )

    if len(chosen.addresses) <= config.chunk_size:
        count, value, decimals = client.reputation.functions.getSummary(
            ref.agent_id, chosen.addresses, tag1 or "", tag2 or ""
        ).call()
        source = "on-chain getSummary"
        calls = 1
    else:
        entries, calls = fetch_feedback_entries(
            client,
            ref,
            chosen.addresses,
            tag1 or "",
            tag2 or "",
            False,
            config.chunk_size,
        )
        count, value, decimals = summarise_like_chain(entries)
        source = "recomputed locally from readAllFeedback"
        warnings.append(
            f"{len(chosen.addresses)} reviewers exceeds chunk_size="
            f"{config.chunk_size}, so getSummary was recomputed locally from the "
            f"individual entries. The arithmetic is identical to the contract's."
        )

    count, value, decimals = int(count), int(value), int(decimals)
    if count and not tag1:
        warnings.append(
            "No tag1 filter was given, so this averages across whatever tags these "
            "reviewers used. Different tags are different scales and averaging them "
            "together is meaningless -- check distinct_tags via get_agent_feedback."
        )
    if count:
        warnings.append(
            f"The registry truncates this average to {decimals} decimal place(s), the "
            f"most common precision in the matching set, so any finer fraction is "
            f"lost. aggregate_feedback keeps it."
        )
    else:
        warnings.append(
            "No feedback from these reviewers matched, so the summary is zero. That "
            "is an absence of data, not a rating of zero."
        )

    return agent_fields(
        ref,
        {
            "count": count,
            "summary_value": value,
            "summary_value_decimals": decimals,
            "average": human_value(value, decimals) if count else None,
            "clients_queried": chosen.addresses,
            "filtered_by_client": True,
            "tag1": tag1 or None,
            "tag2": tag2 or None,
            "includes_revoked": False,
            "source": source,
            "rpc_calls": calls,
            "warnings": warnings,
        },
    )


def get_response_count(
    client: RegistryClient,
    agent: int | str,
    reviewer: str | None = None,
    index: int = ALL_INDEXES,
    responders: Iterable[str] | None = None,
    *,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """How many responses have been appended to feedback on an agent.

    A response is a reply to one feedback entry -- typically the agent's owner
    answering a bad review. Both narrowing arguments are wildcards when
    omitted, and the contract reads them positionally: `reviewer=None` becomes
    address(0), meaning every reviewer, and `index=0` means every entry.

    Note the wildcards do not compose. With no reviewer the contract walks all
    of them and ignores `index` entirely, so asking for "entry 3, any reviewer"
    would silently answer "all entries, all reviewers" -- that combination
    raises instead.

    Raises:
        FeedbackQueryError: For a negative index, or an index without a reviewer.
    """
    ref = _resolve_ref(client, agent, agent_id)
    if index < ALL_INDEXES:
        raise FeedbackQueryError(
            f"A feedback index cannot be negative. Use {ALL_INDEXES} for every entry, "
            f"or {FIRST_INDEX} and up for a specific one."
        )
    if reviewer is None and index != ALL_INDEXES:
        raise FeedbackQueryError(
            f"Index {index} was given with no reviewer. Feedback is indexed per "
            f"reviewer, so entry {index} only identifies an entry once you say whose "
            f"it is -- the registry ignores the index when no reviewer is named, and "
            f"would have counted every response on this agent instead. Pass the "
            f"reviewer address, or drop the index."
        )

    address = Web3.to_checksum_address(reviewer) if reviewer else ZERO_ADDRESS
    responder_list = [Web3.to_checksum_address(entry) for entry in (responders or [])]
    count = int(
        client.reputation.functions.getResponseCount(
            ref.agent_id, address, index, responder_list
        ).call()
    )

    if reviewer is None:
        scope = "every response on this agent, from every reviewer"
    elif index == ALL_INDEXES:
        scope = f"every response to feedback written by {address}"
    else:
        scope = f"responses to entry {index} written by {address}"

    return agent_fields(
        ref,
        {
            "count": count,
            "client": address if reviewer else None,
            "index": index or None,
            "responders": responder_list or None,
            "scope": scope,
        },
    )


# ---- writes ----
#
# Every write returns an execution *plan* -- ordered (to, value, data) calls,
# optionally rendered as signable EOA transactions -- never a broadcast. This
# package holds no key and sends nothing.
#
# All four validate locally first and preflight against the chain second, so a
# caller learns "you cannot rate your own agent" or "index 4 does not exist"
# before any calldata is built. Emitting a transaction that is guaranteed to
# revert wastes a fee and, worse, tells a model the write was attempted.


class SelfFeedbackError(ERC8004Error):
    """The sender owns or operates the agent it is trying to rate (§8.3)."""


class FeedbackWriteError(ERC8004Error):
    """A feedback write was malformed, or would revert as written."""


# require(valueDecimals <= 18) and require(|value| <= 1e38), mirrored so a bad
# argument fails here with a sentence rather than after an RPC round trip.
MAX_VALUE_DECIMALS = 18
MAX_ABS_VALUE = 10**38

# The `starred` convention from the ERC's own table: whole numbers, 0-100.
RATING_TAG = "starred"
MIN_RATING = 0
MAX_RATING = 100

EMPTY_HASH = b"\x00" * 32


def _require_address(from_address: str | None, what: str) -> str:
    if not from_address:
        raise FeedbackWriteError(
            f"{what} needs the address that will send the transaction. Pass "
            f"from_address, or set it once on the toolkit as from_address=."
        )
    try:
        return Web3.to_checksum_address(from_address)
    except (ValueError, TypeError) as err:
        raise FeedbackWriteError(f"{from_address!r} is not a valid Ethereum address.") from err


def _to_bytes32(value: str | bytes | None, name: str) -> bytes:
    """A bytes32 argument, defaulting to zero.

    Zero is meaningful here rather than absent: the spec permits an empty
    feedbackHash when the URI is content-addressed, since an ipfs:// CID
    already commits to the bytes.
    """
    if value is None or value == "":
        return EMPTY_HASH
    try:
        raw = value if isinstance(value, bytes) else Web3.to_bytes(hexstr=HexStr(value))
    except (ValueError, TypeError, BadFunctionCallOutput) as err:
        raise FeedbackWriteError(
            f"{name} must be 32 bytes of hex, e.g. '0x' followed by 64 hex "
            f"characters. Got {value!r}."
        ) from err
    if len(raw) != 32:
        raise FeedbackWriteError(
            f"{name} must be exactly 32 bytes, got {len(raw)}. This is a keccak256 "
            f"hash of the file's contents, not a checksum of your choosing."
        )
    return raw


def _check_value(value: int, value_decimals: int) -> None:
    """The contract's own bounds on a feedback value, enforced locally."""
    if isinstance(value, bool) or not isinstance(value, int):
        # A float here is a silent precision bug: 87.6 cannot be represented
        # exactly, and int128 has no fractional part to put it in.
        raise FeedbackWriteError(
            f"value must be a whole number, not {type(value).__name__}. Fixed-point "
            f"values are expressed with value_decimals: 87.6 is value=876 with "
            f"value_decimals=1, and 99.77% is value=9977 with value_decimals=2."
        )
    if not 0 <= value_decimals <= MAX_VALUE_DECIMALS:
        raise FeedbackWriteError(
            f"value_decimals must be between 0 and {MAX_VALUE_DECIMALS}, got {value_decimals}."
        )
    if abs(value) > MAX_ABS_VALUE:
        raise FeedbackWriteError(
            f"|value| must be at most 1e38, got {value}. The registry stores this as "
            f"an int128 and rejects anything larger."
        )


def _assert_can_rate(client: RegistryClient, ref: AgentRef, sender: str) -> None:
    """Preflight the self-feedback guard, and the existence check inside it.

    `isAuthorizedOrOwner` is the exact predicate giveFeedback reverts on, and
    it reverts with ERC721NonexistentToken for an agent that was never
    registered -- so one call answers both questions. They are surfaced
    separately because they call for completely different fixes: one means
    "you cannot review yourself", the other means "check the id".
    """
    try:
        authorised = client.identity.functions.isAuthorizedOrOwner(sender, ref.agent_id).call()
    except Exception as err:
        if is_nonexistent_token(err):
            raise client.missing_agent(ref.agent_id) from err
        raise
    if authorised:
        raise SelfFeedbackError(
            f"{sender} owns or operates agent {ref.agent_id}, and the registry "
            f"rejects self-feedback: giveFeedback reverts for the agent's owner and "
            f"for any ERC-721 operator it has approved. An agent cannot build its "
            f"own reputation. Rate a different agent, or send from an address with "
            f"no control over this one."
        )


def _write_summary(ref: AgentRef, sender: str, action: str, extra: dict) -> dict:
    return {
        "action": action,
        "agent_id": ref.agent_id,
        "agent_ref": format_agent_ref(ref.agent_id, ref.chain_id, ref.registry),
        "from": sender,
        **extra,
    }


def give_feedback(
    client: RegistryClient,
    agent: int | str,
    value: int,
    value_decimals: int = 0,
    *,
    from_address: str | None = None,
    tag1: str | None = None,
    tag2: str | None = None,
    endpoint: str | None = None,
    feedback_uri: str | None = None,
    feedback_hash: str | bytes | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
    agent_id: int | str | None = None,
) -> dict:
    """Build a plan that records feedback about another agent.

    The value is fixed-point: `value / 10**value_decimals`. The tags carry its
    meaning, and without a tag1 the entry cannot be filtered by scale, so most
    consumers reading by tag will simply not see it.

    Raises:
        FeedbackWriteError: If an argument is out of the contract's bounds.
        SelfFeedbackError: If the sender owns or operates this agent (§8.3).
        AgentNotFound: If the agent was never registered.
    """
    ref = _resolve_ref(client, agent, agent_id)
    sender = _require_address(from_address, "give_feedback")
    _check_value(value, value_decimals)
    hash_bytes = _to_bytes32(feedback_hash, "feedback_hash")

    if hash_bytes != EMPTY_HASH and not feedback_uri:
        raise FeedbackWriteError(
            "feedback_hash was given without feedback_uri, so it would commit to a "
            "file nobody can fetch. Pass the URI too, or drop the hash."
        )
    _assert_can_rate(client, ref, sender)

    warnings: list[str] = []
    if not tag1:
        warnings.append(
            "No tag1 was set. Tags carry the scale of a value, and consumers that "
            "read feedback by tag -- which is the safe way to read it -- will not "
            "see an untagged entry. Consider tag1='starred' for a 0-100 quality "
            "rating."
        )
    if feedback_uri and hash_bytes == EMPTY_HASH:
        warnings.append(
            "No feedback_hash was set, so a reader cannot verify the file at "
            "feedback_uri is the one you meant. This is permitted, and is the norm "
            "for ipfs:// URIs, where the CID already commits to the content."
        )
    warnings.append(
        "Feedback is public and permanent. It can be revoked, which marks it "
        "revoked, but it is never removed from the chain."
    )

    call = make_call(
        client.reputation,
        "giveFeedback",
        [
            ref.agent_id,
            value,
            value_decimals,
            tag1 or "",
            tag2 or "",
            endpoint or "",
            feedback_uri or "",
            hash_bytes,
        ],
        role=ROLE_ACTION,
        description=(
            f"Record feedback of {human_value(value, value_decimals)} on agent "
            f"{ref.agent_id}" + (f" tagged {tag1!r}" if tag1 else "")
        ),
        gas_key="give_feedback",
    )
    summary = _write_summary(
        ref,
        sender,
        "give_feedback",
        {
            "value": value,
            "value_decimals": value_decimals,
            "human_value": human_value(value, value_decimals),
            "tag1": tag1 or None,
            "tag2": tag2 or None,
            "endpoint": endpoint or None,
            "feedback_uri": feedback_uri or None,
            "feedback_hash": "0x" + hash_bytes.hex() if hash_bytes != EMPTY_HASH else None,
            "warnings": warnings,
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


def give_rating(
    client: RegistryClient,
    agent: int | str,
    score: int,
    *,
    from_address: str | None = None,
    tag2: str | None = None,
    endpoint: str | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
    agent_id: int | str | None = None,
) -> dict:
    """Rate an agent 0-100 on the `starred` scale. What most callers want.

    A thin wrapper over give_feedback that fixes the shape of the common case:
    a whole number, no decimals, tagged `starred`, which is the convention the
    ERC's own table uses for quality. Range-checked here rather than left to
    the contract, which accepts any int128 and would happily store 5000.
    """
    if isinstance(score, bool) or not isinstance(score, int):
        raise FeedbackWriteError(
            f"score must be a whole number from {MIN_RATING} to {MAX_RATING}, "
            f"not {type(score).__name__}. For a fractional rating use "
            f"give_feedback with value_decimals."
        )
    if not MIN_RATING <= score <= MAX_RATING:
        raise FeedbackWriteError(
            f"score must be between {MIN_RATING} and {MAX_RATING}, got {score}. "
            f"The 'starred' tag means a 0-100 quality rating by convention, and a "
            f"value outside it would be read as that scale by everyone else. Use "
            f"give_feedback with your own tag1 if you mean a different scale."
        )
    return give_feedback(
        client,
        agent,
        score,
        0,
        from_address=from_address,
        tag1=RATING_TAG,
        tag2=tag2,
        endpoint=endpoint,
        tx_mode=tx_mode,
        gas_cfg=gas_cfg,
        nonce=nonce,
        agent_id=agent_id,
    )


def revoke_feedback(
    client: RegistryClient,
    agent: int | str,
    index: int,
    *,
    from_address: str | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
    agent_id: int | str | None = None,
) -> dict:
    """Build a plan that withdraws feedback the sender wrote earlier.

    You can only revoke your own: the contract indexes by `msg.sender`, so the
    index is a position in *this sender's* history with this agent, not a
    global one. Revoking marks the entry revoked and excludes it from every
    default read; it does not delete it.

    Raises:
        FeedbackQueryError: If the index is not 1-based or does not exist.
        FeedbackWriteError: If the entry is already revoked.
    """
    ref = _resolve_ref(client, agent, agent_id)
    sender = _require_address(from_address, "revoke_feedback")

    # Reuses the read path so the "you have written 2 entries, 5 is out of
    # range" message is written once and stays consistent between them.
    existing = read_feedback(client, ref.agent_id, sender, index)["feedback"]
    if existing["is_revoked"]:
        raise FeedbackWriteError(
            f"Entry {index} on agent {ref.agent_id} is already revoked, and the "
            f"registry rejects revoking it twice. Nothing to do."
        )

    call = make_call(
        client.reputation,
        "revokeFeedback",
        [ref.agent_id, index],
        role=ROLE_ACTION,
        description=f"Revoke your feedback entry {index} on agent {ref.agent_id}",
        gas_key="revoke_feedback",
    )
    summary = _write_summary(
        ref,
        sender,
        "revoke_feedback",
        {
            "index": index,
            "revoking": existing,
            "warnings": [
                "Revoking marks the entry revoked; it stays on-chain and is still "
                "readable with include_revoked. It cannot be un-revoked."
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


def append_response(
    client: RegistryClient,
    agent: int | str,
    reviewer: str,
    index: int,
    response_uri: str,
    *,
    response_hash: str | bytes | None = None,
    from_address: str | None = None,
    tx_mode: str = "eoa",
    gas_cfg: GasConfig | None = None,
    nonce: int | None = None,
    agent_id: int | str | None = None,
) -> dict:
    """Build a plan that replies to one feedback entry.

    Typically the agent's owner answering a review. Note the registry does not
    restrict who may respond -- anyone can append to anyone's feedback, and a
    reader must judge a response by its author, exactly as with the feedback
    itself.

    Raises:
        FeedbackWriteError: If the URI is empty or the hash is malformed.
        FeedbackQueryError: If the entry being answered does not exist.
    """
    ref = _resolve_ref(client, agent, agent_id)
    sender = _require_address(from_address, "append_response")
    address = Web3.to_checksum_address(reviewer)

    if not (response_uri or "").strip():
        raise FeedbackWriteError(
            "response_uri cannot be empty -- the registry rejects it. A response is "
            "a pointer to a document, not an inline message."
        )
    hash_bytes = _to_bytes32(response_hash, "response_hash")
    # Confirms the entry exists before building calldata, and reuses the read
    # path's range message when it does not.
    answering = read_feedback(client, ref.agent_id, address, index)["feedback"]

    call = make_call(
        client.reputation,
        "appendResponse",
        [ref.agent_id, address, index, response_uri, hash_bytes],
        role=ROLE_ACTION,
        description=(f"Respond to {address}'s feedback entry {index} on agent {ref.agent_id}"),
        gas_key="append_response",
    )
    summary = _write_summary(
        ref,
        sender,
        "append_response",
        {
            "client": address,
            "index": index,
            "response_uri": response_uri,
            "response_hash": "0x" + hash_bytes.hex() if hash_bytes != EMPTY_HASH else None,
            "answering": answering,
            "warnings": [
                "Anyone may respond to any feedback -- the registry does not check "
                "that you are the agent's owner. A response carries no more "
                "authority than its author does."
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
