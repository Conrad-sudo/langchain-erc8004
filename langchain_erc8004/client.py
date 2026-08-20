"""
RegistryClient -- the RPC binding, address resolution and contract cache that
every registry module builds on.

Deliberately free of any LangChain import. `registries/`, `resolution.py` and
`aggregate.py` all sit on this, and keeping the seam here means a plain-web3 or
MCP consumer can use the whole core without pulling in an agent framework.
Only toolkit.py knows what a tool is; it translates the exceptions raised here
into LangChain's ToolException.

Three things this class owns, because all three are wrong if done per-call:

  * **Address resolution.** ERC-8004's vanity addresses are identical across
    every chain of a class, so the pair follows from the chain's mainnet flag
    (networks.py). A caller override always wins, and an unregistered chain is
    served entirely by overrides rather than rejected.
  * **Contract caching.** One Contract object per (address, ABI), built once.
  * **The version handshake.** These are UUPS proxies whose implementation the
    proxy owner can swap. Reading getVersion() once at construction turns
    "the ABI silently changed under you" into a warning at startup instead of
    a MismatchedABI twenty tool calls later.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

from eth_typing import ABI, ChecksumAddress
from requests.exceptions import RequestException
from web3 import Web3
from web3.contract import Contract
from web3.exceptions import (
    BadFunctionCallOutput,
    ContractLogicError,
    MismatchedABI,
    Web3Exception,
)

from .abis import (
    IDENTITY_REGISTRY_ABI,
    REPUTATION_REGISTRY_ABI,
    VALIDATION_REGISTRY_ABI,
)
from .networks import EXPECTED_VERSION_PREFIX, addresses_for, chain_name
from .plans import register_error_abi

logger = logging.getLogger(__name__)


def redact_url(url: str) -> str:
    """An RPC URL safe to put in an error message, log, or model transcript.

    Provider endpoints routinely carry the API key in the path
    (`.../v2/<key>`) or the query string. Those messages travel further than
    people expect -- into agent transcripts, tool-error text handed back to a
    model, and logs -- so the credential is stripped and only the host and
    shape survive. A key that leaks this way is indistinguishable from one
    that was pasted publicly.
    """
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "<malformed url>"
    if not parsed.netloc:
        return url
    path = "/…" if parsed.path.strip("/") else ""
    query = "?…" if parsed.query else ""
    return f"{parsed.scheme}://{parsed.netloc}{path}{query}"


# Raw failures this package converts rather than propagates. MismatchedABI in
# particular bypasses LangChain's handle_tool_error and would reach a model as
# an unformatted stack trace.
#
# RequestException is here because web3's HTTP provider does not wrap transport
# faults: a 429 from a public RPC surfaces as a bare requests.HTTPError, which
# is not a Web3Exception and would escape untouched. Rate limiting is the most
# common failure on a shared endpoint, so this is a hot path, not an edge case.
# Found by running the identity tools against Base mainnet, not by reading.
WEB3_ERRORS = (
    ContractLogicError,
    BadFunctionCallOutput,
    MismatchedABI,
    Web3Exception,
    RequestException,
    ValueError,
)


class ERC8004Error(Exception):
    """Base for every error this package raises from its framework-agnostic core."""


class RegistryNotConfigured(ERC8004Error):
    """A registry was used that this client has no address for."""


class AgentNotFound(ERC8004Error):
    """The queried agentId has never been registered on this chain."""


# ERC721NonexistentToken(uint256). Every read keyed by agentId reverts with
# this when the agent does not exist, which makes it the single most common
# failure in the package.
#
# Verified against Base mainnet 2026-08-17: web3 v7 raises ContractCustomError
# carrying the *undecoded* payload, even though the error is in our ABI. So
# the selector match below is what produces a readable message -- the ABI entry
# alone does not buy it.
NONEXISTENT_TOKEN_SELECTOR = "0x7e273289"

# Every other custom error these registries can raise, so a reverted plan says
# `ERC721InvalidReceiver(...)` rather than quoting four bytes of hex twice.
# Registered here because this is where the ABIs already are, and at import
# time because a revert can surface before any client is built.
for _registry_abi in (
    IDENTITY_REGISTRY_ABI,
    REPUTATION_REGISTRY_ABI,
    VALIDATION_REGISTRY_ABI,
):
    register_error_abi(_registry_abi)


def is_nonexistent_token(err: Exception) -> bool:
    """Whether a web3 failure is ERC721NonexistentToken rather than a real fault."""
    payload = getattr(err, "data", None)
    if not isinstance(payload, str) and err.args:
        payload = err.args[0]
    return isinstance(payload, str) and payload.lower().startswith(NONEXISTENT_TOKEN_SELECTOR)


class RegistryClient:
    """Binds to one RPC endpoint and resolves the ERC-8004 registries on it.

    Construction issues up to three RPC calls: a connection probe, a chain_id
    read, and (unless `check_version=False`) one getVersion() per configured
    registry. Nothing else here touches the network.
    """

    def __init__(
        self,
        rpc_url: str,
        *,
        identity_registry: str | None = None,
        reputation_registry: str | None = None,
        validation_registry: str | None = None,
        check_version: bool = True,
        request_timeout: float = 20.0,
    ) -> None:
        """
        Args:
            rpc_url: HTTP RPC endpoint for the chain this instance targets.
            identity_registry: Override for the Identity Registry address.
                Required on a chain absent from KNOWN_NETWORKS.
            reputation_registry: Override for the Reputation Registry address.
            validation_registry: Validation Registry address. There is **no**
                canonical deployment of this registry on any chain, so it has
                no default and the validation tools stay disabled until one is
                supplied. See registries/validation.py.
            check_version: Whether to read getVersion() at construction and
                warn on a major-version drift. Turn off to save RPC calls when
                the caller already knows what it is talking to.
            request_timeout: Per-request HTTP timeout, in seconds.

        Raises:
            ConnectionError: If the RPC endpoint does not respond.
            ERC8004Error: If the chain is unregistered and no address override
                was supplied for a registry that needs one.
        """
        self.w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": request_timeout}))
        if not self.w3.is_connected():
            raise ConnectionError(f"Could not connect to RPC endpoint: {redact_url(rpc_url)}")

        self.chain_id: int = self.w3.eth.chain_id
        self.chain_name: str = chain_name(self.chain_id)

        identity, reputation = self._resolve_pair(
            self.chain_id, identity_registry, reputation_registry
        )
        self.identity_registry: ChecksumAddress = identity
        self.reputation_registry: ChecksumAddress = reputation
        self.validation_registry: ChecksumAddress | None = (
            Web3.to_checksum_address(validation_registry) if validation_registry else None
        )

        self._contract_cache: dict[tuple[ChecksumAddress, int], Contract] = {}
        # Populated by _check_versions; stays empty when check_version=False, so
        # registry_info() reads it live rather than reporting a stale blank.
        self.versions: dict[str, str] = {}
        self.version_warnings: list[str] = []

        if check_version:
            self._check_versions()

    # ---- address resolution ----

    @staticmethod
    def _resolve_pair(
        chain_id: int,
        identity_override: str | None,
        reputation_override: str | None,
    ) -> tuple[ChecksumAddress, ChecksumAddress]:
        """Caller overrides win; the chain's registered pair fills the rest.

        An unregistered chain is not an error in itself -- new chains reuse the
        same vanity addresses, and a table that rejected them would make this
        package need a release per chain launch. It only fails when a needed
        address has no source at all.
        """
        known = addresses_for(chain_id)
        identity = identity_override or (known[0] if known else None)
        reputation = reputation_override or (known[1] if known else None)

        if identity is None or reputation is None:
            missing = [
                name
                for name, value in (
                    ("identity_registry", identity),
                    ("reputation_registry", reputation),
                )
                if not value
            ]
            raise ERC8004Error(
                f"Chain {chain_id} is not in KNOWN_NETWORKS, so {' and '.join(missing)} "
                f"must be supplied explicitly. ERC-8004 uses the same address on every "
                f"chain of a class, so the values are most likely the canonical ones: "
                f"see langchain_erc8004.networks for both pairs."
            )
        return Web3.to_checksum_address(identity), Web3.to_checksum_address(reputation)

    # ---- contracts ----

    def _contract(self, address: ChecksumAddress, abi: ABI) -> Contract:
        key = (address, id(abi))
        if key not in self._contract_cache:
            self._contract_cache[key] = self.w3.eth.contract(address=address, abi=abi)
        return self._contract_cache[key]

    @property
    def identity(self) -> Contract:
        return self._contract(self.identity_registry, IDENTITY_REGISTRY_ABI)

    @property
    def reputation(self) -> Contract:
        return self._contract(self.reputation_registry, REPUTATION_REGISTRY_ABI)

    @property
    def validation(self) -> Contract:
        """The Validation Registry, if the caller supplied an address for it.

        Raises:
            RegistryNotConfigured: Always, unless `validation_registry` was
                passed at construction. This is not an oversight -- ERC-8004's
                Validation Registry has no canonical deployment on any chain.
        """
        if self.validation_registry is None:
            raise RegistryNotConfigured(
                "No Validation Registry address is configured. Unlike the Identity "
                "and Reputation registries, ERC-8004's Validation Registry has no "
                "canonical deployment on any chain -- every address in the upstream "
                "table is zero. If you are running your own, pass it explicitly: "
                "ERC8004Toolkit(..., validation_registry='0x...')."
            )
        return self._contract(self.validation_registry, VALIDATION_REGISTRY_ABI)

    # ---- version handshake ----

    def _read_version(self, contract: Contract) -> str | None:
        """getVersion() as a string, or None if it could not be read."""
        try:
            return contract.functions.getVersion().call()
        except WEB3_ERRORS:
            return None

    def _check_versions(self) -> None:
        """Read each registry's version once and warn on anything unexpected.

        Never fatal. A patch or minor bump is routine, and a construction that
        hard-failed on it would break every consumer the moment upstream
        shipped 2.0.1. An unreadable version is also only a warning: at this
        point a flaky endpoint and a mistyped address look identical, and the
        first real call will say which it was far more precisely.
        """
        targets: list[tuple[str, ChecksumAddress, Contract]] = [
            ("identity", self.identity_registry, self.identity),
            ("reputation", self.reputation_registry, self.reputation),
        ]
        if self.validation_registry is not None:
            targets.append(("validation", self.validation_registry, self.validation))

        for name, address, contract in targets:
            version = self._read_version(contract)
            if version is None:
                self._warn(
                    f"Could not read getVersion() from the {name} registry at "
                    f"{address} on {self.chain_name}. The endpoint may be flaky, or "
                    f"the address may not be a registry -- calls will fail if so."
                )
                continue
            self.versions[name] = version
            if not version.startswith(EXPECTED_VERSION_PREFIX):
                self._warn(
                    f"The {name} registry at {address} on {self.chain_name} reports "
                    f"version {version!r}; this package was built against "
                    f"{EXPECTED_VERSION_PREFIX}x. These are UUPS proxies, so the ABI "
                    f"can change under you -- check for a package update if calls "
                    f"start failing."
                )

    def _warn(self, message: str) -> None:
        self.version_warnings.append(message)
        logger.warning(message)

    # ---- introspection ----

    def registry_info(self) -> dict[str, Any]:
        """Addresses, versions, and whether the two registries are actually paired.

        The pairing check matters: the Reputation Registry stores the Identity
        Registry it trusts, and every feedback write is validated against that
        one. A reputation contract pointing at a different identity contract
        than the one you are reading agents from would produce results that
        look fine and mean nothing.
        """
        info: dict[str, Any] = {
            "chain_id": self.chain_id,
            "chain_name": self.chain_name,
            "identity_registry": {
                "address": self.identity_registry,
                "version": self.versions.get("identity") or self._read_version(self.identity),
            },
            "reputation_registry": {
                "address": self.reputation_registry,
                "version": self.versions.get("reputation")
                or self._read_version(self.reputation),
            },
            "validation_registry": None,
            "warnings": list(self.version_warnings),
        }

        paired_identity = self._paired_identity()
        info["reputation_registry"]["identity_registry"] = paired_identity
        info["registries_paired"] = (
            None
            if paired_identity is None
            else paired_identity.lower() == self.identity_registry.lower()
        )
        if info["registries_paired"] is False:
            info["warnings"].append(
                f"The reputation registry is bound to identity registry "
                f"{paired_identity}, not the {self.identity_registry} this client "
                f"reads agents from. Feedback read here may describe different agents."
            )

        if self.validation_registry is not None:
            info["validation_registry"] = {
                "address": self.validation_registry,
                "version": self.versions.get("validation")
                or self._read_version(self.validation),
            }
        return info

    def missing_agent(self, agent_id: int) -> AgentNotFound:
        """The error every agent-keyed read raises when the agent does not exist."""
        return AgentNotFound(
            f"Agent {agent_id} is not registered on {self.chain_name} "
            f"(chain {self.chain_id}), according to the identity registry at "
            f"{self.identity_registry}."
        )

    def _paired_identity(self) -> str | None:
        """getIdentityRegistry() from the reputation side, or None if unreadable."""
        try:
            return self.reputation.functions.getIdentityRegistry().call()
        except WEB3_ERRORS:
            return None
