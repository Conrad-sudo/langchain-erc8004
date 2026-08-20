"""
Agent references: the three ways an agent can be named, and one way out.

ERC-8004 identifies an agent globally as `{namespace}:{chainId}:{registry}`
plus an `agentId`. A bare `412` is only meaningful next to the chain and
registry it was read from, so every tool that names an agent accepts all three
forms and resolves them here:

    412                                    -> this toolkit's chain and registry
    "eip155:8453:0x8004A1...:412"          -> fully qualified, must match
    "eip155:8453:0x8004A1..." + agent_id   -> the spec's agentRegistry form

**A qualified reference that disagrees with the toolkit is rejected, never
silently redirected.** Agent 412 on Base and agent 412 on Optimism are
unrelated parties who happen to share a number. Quietly reading the local one
because it was easier is how an agent gets talked into trusting a stranger --
so a mismatch raises, and the caller re-points the toolkit if they meant it.

Framework-agnostic: no LangChain import. toolkit.py turns these errors into
ToolException.
"""

from __future__ import annotations

from dataclasses import dataclass

from .client import ERC8004Error

# The only CAIP-2 namespace ERC-8004 uses on EVM chains. Anything else is a
# different address space, not a formatting variant.
EIP155 = "eip155"


class AgentRefError(ERC8004Error):
    """An agent reference was malformed, or named a chain/registry we are not on."""


@dataclass(frozen=True)
class AgentRef:
    """A fully-resolved agent reference."""

    agent_id: int
    chain_id: int
    registry: str

    def __str__(self) -> str:
        return format_agent_ref(self.agent_id, self.chain_id, self.registry)


def format_registry_ref(chain_id: int, registry: str) -> str:
    """The spec's `agentRegistry` string: `eip155:{chainId}:{registry}`.

    This is the exact form a registration file must carry for §7.4's
    verification to match, so it is produced here rather than interpolated at
    each call site.
    """
    return f"{EIP155}:{chain_id}:{registry}"


def format_agent_ref(agent_id: int, chain_id: int, registry: str) -> str:
    """The fully-qualified reference: `eip155:{chainId}:{registry}:{agentId}`."""
    return f"{format_registry_ref(chain_id, registry)}:{agent_id}"


def agent_fields(ref: AgentRef, extra: dict) -> dict:
    """Every result carries what it is about, so a transcript stays readable.

    Shared by the identity and reputation modules: a feedback list and an owner
    read must agree on how they name their subject, or a model correlating the
    two has to guess.
    """
    return {
        "agent_id": ref.agent_id,
        "chain_id": ref.chain_id,
        "agent_ref": format_agent_ref(ref.agent_id, ref.chain_id, ref.registry),
        **extra,
    }


def _coerce_id(value: object, *, source: str) -> int:
    """An agent id as a positive int, or a readable error."""
    if isinstance(value, bool):  # bool is an int; nobody means True here
        raise AgentRefError(f"{source} is not a valid agent id: {value!r}")
    if isinstance(value, int):
        agent_id = value
    else:
        text = str(value).strip()
        if not text.isdigit():
            raise AgentRefError(
                f"{source} is not a valid agent id: {value!r}. Expected a number "
                f"like 412, or a full reference like "
                f"'eip155:8453:0x8004A169FB4a3325136EB29fA0ceB6D2e539a432:412'."
            )
        agent_id = int(text)
    # agentIds come from `agentId = $._lastId++` -- a *post*-increment on a
    # slot that starts at zero, so the first agent ever registered is agent 0.
    # This package rejected 0 until 2026-08-19; agent 0 is registered and
    # resolvable on both Base mainnet and Sepolia, so that was refusing to read
    # a real agent. Only a negative id is impossible.
    #
    # Not to be confused with feedbackIndex, which really is 1-based: the
    # reputation registry uses `++$._lastIndex`, a pre-increment.
    if agent_id < 0:
        raise AgentRefError(
            f"{source} must not be negative, got {agent_id}. ERC-8004 mints ids from 0 upward."
        )
    return agent_id


def parse_agent_ref(
    ref: int | str,
    *,
    chain_id: int,
    identity_registry: str,
    agent_id: int | str | None = None,
) -> AgentRef:
    """Resolve any of the three reference forms against this toolkit's binding.

    Args:
        ref: A bare agent id, a fully-qualified `eip155:chain:registry:id`, or
            an `eip155:chain:registry` to be paired with `agent_id`.
        chain_id: The chain this toolkit is bound to.
        identity_registry: The registry this toolkit reads agents from.
        agent_id: Required only when `ref` is a bare registry reference.

    Raises:
        AgentRefError: On a malformed reference, an unsupported namespace, or a
            chain/registry that is not the one this toolkit is bound to.
    """
    if isinstance(ref, int) or (isinstance(ref, str) and ":" not in ref):
        return AgentRef(_coerce_id(ref, source="agent"), chain_id, identity_registry)

    parts = str(ref).split(":")
    if len(parts) not in (3, 4):
        raise AgentRefError(
            f"Malformed agent reference {ref!r}. Expected "
            f"'eip155:{{chainId}}:{{registry}}' or "
            f"'eip155:{{chainId}}:{{registry}}:{{agentId}}'."
        )

    namespace, ref_chain, ref_registry = parts[0], parts[1], parts[2]
    if namespace.lower() != EIP155:
        raise AgentRefError(
            f"Unsupported namespace {namespace!r} in {ref!r}. This package speaks "
            f"{EIP155!r} (EVM chains) only."
        )
    if not ref_chain.isdigit():
        raise AgentRefError(f"Malformed chain id {ref_chain!r} in {ref!r}.")

    # Both mismatches below are rejected rather than followed. See the module
    # docstring: same number, different party.
    if int(ref_chain) != chain_id:
        raise AgentRefError(
            f"{ref!r} names chain {ref_chain}, but this toolkit is bound to chain "
            f"{chain_id}. Agent ids are per-chain and unrelated across chains -- "
            f"build a toolkit for chain {ref_chain} if that is the agent you mean."
        )
    if ref_registry.lower() != identity_registry.lower():
        raise AgentRefError(
            f"{ref!r} names identity registry {ref_registry}, but this toolkit reads "
            f"agents from {identity_registry}. These are different registries; their "
            f"agent ids do not correspond."
        )

    if len(parts) == 4:
        if agent_id is not None and _coerce_id(agent_id, source="agent_id") != _coerce_id(
            parts[3], source="agent reference"
        ):
            raise AgentRefError(
                f"{ref!r} ends in agent id {parts[3]}, but agent_id={agent_id!r} was "
                f"also given. Pass one or the other."
            )
        resolved = _coerce_id(parts[3], source="agent reference")
    else:
        if agent_id is None:
            raise AgentRefError(
                f"{ref!r} names a registry but no agent. Either append the id "
                f"('{ref}:412') or pass agent_id separately."
            )
        resolved = _coerce_id(agent_id, source="agent_id")

    return AgentRef(resolved, chain_id, identity_registry)
