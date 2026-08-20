"""
Client-side aggregation of feedback, at full precision (§8.4).

The registry's own `getSummary` normalises every value to 18 decimals,
averages, then truncates the result to the most frequent `valueDecimals` in the
matching set. For whole-number ratings -- which is what `starred` is, and what
most live feedback uses -- that means the average of 88, 88 and 87 is reported
as **87**. Correct for on-chain composability, useless for showing a human or
ranking two agents that both round to 87.

So this module fetches the entries and does the arithmetic here, in
`decimal.Decimal`, and adds the things one number cannot express: a median, a
spread, and how many distinct reviewers are actually behind it.

Two decisions worth knowing about before reading the code:

  * **Mixed tags do not get an overall number.** `starred` is 0-100,
    `responseTime` is milliseconds, `uptime` is a percentage. Averaging across
    them is arithmetic on unrelated units, so the per-tag breakdown is always
    returned and the top-level `overall` is withheld unless the caller filters
    to one tag or opts in explicitly. This is not hypothetical: Base agent 100
    carries seven different tag1 values.
  * **Nothing here is a trust score.** The reviewer set is the caller's choice
    and travels with the result. An average over reviewers an attacker
    controls is exactly as manufacturable as the raw feedback was.

Arithmetic notes, because "use Decimal" is not by itself enough to be exact:

  * Sums are accumulated as Python **integers** at a common scale, so no
    precision context can round them.
  * `min`, `max` and `median` are exact and are reported in full -- a median of
    two whole numbers is x.5 and nothing else.
  * `mean` and `stdev` are the only derived values that can be irrational or
    non-terminating, so they alone are rounded, half-even, to a stated
    `precision` that the result reports.

Framework-agnostic: toolkit.py wraps this as a tool and converts its errors.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Any

from .agents import agent_fields, parse_agent_ref
from .client import RegistryClient
from .registries.reputation import (
    DEFAULT_CONFIG,
    ReputationConfig,
    fetch_feedback_entries,
    format_decimal,
    normalise_clients,
    summarise_like_chain,
    to_decimal,
)

# Decimal places for mean and stdev, when the entries do not imply more. Two is
# enough to make 87.67 distinguishable from 87, which is the whole point.
MIN_PRECISION = 2

# Extra places beyond the finest precision present. `valueDecimals` is capped
# at 18 on write, so this tops out at 20.
EXTRA_PRECISION = 2

# A reviewer writing more than this share of the entries is doing most of the
# talking, and the mean is closer to their opinion than to a consensus.
DOMINANT_SHARE = Decimal("0.5")

# Enough headroom that intermediate sums and the square root never round in a
# way the reported precision could see.
GUARD_DIGITS = 30


def _precision(entries: list[dict[str, Any]]) -> int:
    """How many decimal places to report a derived value to."""
    finest = max((entry["value_decimals"] for entry in entries), default=0)
    return max(finest + EXTRA_PRECISION, MIN_PRECISION)


def _exact_sum(entries: list[dict[str, Any]]) -> tuple[int, int]:
    """The total as `(scaled_integer, scale)`, summed without any rounding.

    Entries can carry different `valueDecimals`, so they are lifted to the
    finest scale present and added as plain ints. Python ints are unbounded, so
    unlike a Decimal accumulation this cannot silently round however many
    entries arrive or however large they are.
    """
    scale = max((entry["value_decimals"] for entry in entries), default=0)
    total = sum(entry["value"] * 10 ** (scale - entry["value_decimals"]) for entry in entries)
    return total, scale


def _stats(entries: list[dict[str, Any]], places: int) -> dict[str, Any]:
    """count, mean, median, min, max, stdev and reviewer count for one set."""
    values = [to_decimal(entry["value"], entry["value_decimals"]) for entry in entries]
    count = len(values)
    total, scale = _exact_sum(entries)

    ordered = sorted(values)
    middle = count // 2
    median = (
        ordered[middle]
        if count % 2
        # Halving a decimal is exact -- 2 divides 10 -- so an even-length
        # median never needs rounding.
        else (ordered[middle - 1] + ordered[middle]) / 2
    )

    with localcontext() as ctx:
        ctx.prec = len(str(abs(total))) + places + GUARD_DIGITS
        # The unrounded mean, used for the variance so the spread is not
        # computed against an already-rounded centre.
        mean = Decimal(total).scaleb(-scale) / count
        variance = sum(((value - mean) ** 2 for value in values), Decimal(0)) / count
        stdev = variance.sqrt()
        quantum = Decimal(1).scaleb(-places)
        mean_out = mean.quantize(quantum, rounding=ROUND_HALF_EVEN)
        stdev_out = stdev.quantize(quantum, rounding=ROUND_HALF_EVEN)

    return {
        "count": count,
        "distinct_clients": len({entry["client"] for entry in entries}),
        "mean": format_decimal(mean_out),
        "median": format_decimal(median),
        "min": format_decimal(ordered[0]),
        "max": format_decimal(ordered[-1]),
        "stdev": format_decimal(stdev_out),
        "value_decimals_seen": sorted({entry["value_decimals"] for entry in entries}),
        # Per-group, not only overall: a tag can be dominated by one address
        # while the whole set looks broadly reviewed, and the withheld-overall
        # case has no top-level block to hang the warning on at all.
        "warnings": _concentration_warning(entries),
    }


def _concentration_warning(entries: list[dict[str, Any]]) -> list[str]:
    """Warn when one reviewer wrote most of what is being averaged."""
    if len(entries) < 4:
        return []
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["client"]] = counts.get(entry["client"], 0) + 1
    loudest, written = max(counts.items(), key=lambda item: item[1])
    share = Decimal(written) / len(entries)
    if share <= DOMINANT_SHARE:
        return []
    return [
        f"{loudest} wrote {written} of {len(entries)} entries. The mean is closer to "
        f"one reviewer's opinion than to a consensus, and nothing stops a single "
        f"address writing feedback repeatedly."
    ]


def aggregate_entries(
    entries: list[dict[str, Any]],
    *,
    tag1: str | None = None,
    allow_mixed_tags: bool = False,
    precision: int | None = None,
) -> dict[str, Any]:
    """Statistics over feedback entries already in hand. No network access.

    Split out from `aggregate_feedback` so the arithmetic is testable without a
    chain, and so a caller who already holds entries from `get_agent_feedback`
    can aggregate them without paying for the reads twice.

    Args:
        entries: Feedback entries in the shape registries.reputation returns.
        tag1: The tag these entries were filtered to, if any. Only affects
            whether the overall block is withheld -- no filtering happens here.
        allow_mixed_tags: Compute an overall block even when the entries span
            several tags. Off by default; see the module docstring.
        precision: Decimal places for mean and stdev. Derived from the entries
            when omitted.
    """
    live = [entry for entry in entries if not entry["is_revoked"]]
    places = precision if precision is not None else _precision(live)

    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in live:
        groups.setdefault(entry["tag1"], []).append(entry)
    by_tag = {tag: _stats(rows, places) for tag, rows in sorted(groups.items())}

    mixed = len(groups) > 1
    withheld = mixed and not allow_mixed_tags and not tag1
    reason = None
    warnings: list[str] = []

    if not live:
        overall = None
        reason = "no-entries"
    elif withheld:
        overall = None
        reason = "mixed-tags"
        warnings.append(
            f"No overall average is given: these entries span {len(groups)} different "
            f"tag1 values ({', '.join(repr(tag) for tag in sorted(groups))}), and tags "
            f"carry the scale -- 'starred' is 0-100, 'responseTime' is milliseconds. "
            f"Averaging them together produces a number with no meaning. Use the "
            f"per-tag breakdown, filter with tag1, or pass allow_mixed_tags=true if "
            f"you know these particular tags are comparable."
        )
    else:
        overall = _stats(live, places)
        if mixed:
            warnings.append(
                f"allow_mixed_tags was set, so this average spans "
                f"{len(groups)} unrelated tag scales. Read it with that in mind."
            )
        warnings.extend(overall["warnings"])

    # Surfaced at the top level too, because a reader who stops at `warnings`
    # would otherwise miss it entirely when the overall block is withheld.
    dominated = [tag for tag, stats in by_tag.items() if stats["warnings"]]
    if dominated and overall is None:
        warnings.append(
            f"{len(dominated)} tag(s) are dominated by a single reviewer "
            f"({', '.join(repr(tag) for tag in dominated)}). See the warnings inside "
            f"each by_tag entry -- those averages are one address's opinion repeated, "
            f"and repeating it costs that address nothing."
        )

    # Free: the same entries, run through the contract's arithmetic. Two tools
    # reporting different averages for one agent reads as a bug unless the
    # difference is shown side by side.
    count, value, decimals = summarise_like_chain(entries)
    chain_average = format_decimal(to_decimal(value, decimals)) if count else None

    return {
        "count": len(live),
        "distinct_clients": len({entry["client"] for entry in live}),
        "distinct_tags": sorted(groups),
        "precision": places,
        "overall": overall,
        "overall_withheld_reason": reason,
        "by_tag": by_tag,
        "on_chain_equivalent": {
            "summary_value": value,
            "summary_value_decimals": decimals,
            "average": chain_average,
            "note": (
                "What the registry's getSummary would return for this same set. It "
                "truncates to the most common valueDecimals, so it is the number an "
                "on-chain consumer sees, not the most accurate one."
            ),
        },
        "warnings": warnings,
    }


def aggregate_feedback(
    client: RegistryClient,
    agent: int | str,
    clients: list[str] | None = None,
    *,
    tag1: str | None = None,
    tag2: str | None = None,
    include_revoked: bool = False,
    allow_mixed_tags: bool = False,
    precision: int | None = None,
    config: ReputationConfig = DEFAULT_CONFIG,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """Fetch feedback from named reviewers and aggregate it at full precision.

    The read to prefer when the question is "how good is this agent, according
    to these reviewers" -- it keeps the fraction `getSummary` throws away and
    reports the spread, so a 90 average from five reviewers who all said 90 is
    distinguishable from one where half said 100 and half said 80.

    `clients` is required for the same reason as everywhere else in this
    package: an average over reviewers nobody named is not evidence.

    Raises:
        FeedbackQueryError: If no reviewers are available, or too many are.
    """
    ref = parse_agent_ref(
        agent,
        chain_id=client.chain_id,
        identity_registry=client.identity_registry,
        agent_id=agent_id,
    )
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

    result = aggregate_entries(
        entries,
        tag1=tag1,
        allow_mixed_tags=allow_mixed_tags,
        precision=precision,
    )
    warnings = list(chosen.warnings) + result["warnings"]
    if chosen.from_allowlist:
        warnings.append(
            f"No reviewers were named, so the toolkit's client_allowlist was used "
            f"({len(chosen.addresses)} address(es))."
        )
    if not entries:
        warnings.append(
            f"No feedback from these reviewers matched. That is an absence of data, "
            f"not a rating of zero -- and it is not evidence that agent "
            f"{ref.agent_id} is unregistered, since the Reputation Registry does not "
            f"check that on reads."
        )

    return agent_fields(
        ref,
        {
            **result,
            "clients_queried": chosen.addresses,
            "filtered_by_client": True,
            "tag1": tag1 or None,
            "tag2": tag2 or None,
            "include_revoked": include_revoked,
            "rpc_calls": calls,
            "warnings": warnings,
        },
    )
