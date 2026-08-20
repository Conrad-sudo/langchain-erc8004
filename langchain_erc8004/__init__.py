"""LangChain tools for the ERC-8004 Trustless Agents registries."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .abis import (
    IDENTITY_REGISTRY_ABI,
    REPUTATION_REGISTRY_ABI,
    VALIDATION_REGISTRY_ABI,
)
from .agents import AgentRef, AgentRefError, format_agent_ref, parse_agent_ref
from .client import (
    AgentNotFound,
    ERC8004Error,
    RegistryClient,
    RegistryNotConfigured,
)
from .networks import (
    IDENTITY_MAINNET,
    IDENTITY_TESTNET,
    KNOWN_NETWORKS,
    REPUTATION_MAINNET,
    REPUTATION_TESTNET,
    ChainInfo,
)
from .plans import (
    DEFAULT_GAS,
    FALLBACK_GAS,
    ROLE_ACTION,
    GasConfig,
    build_plan,
    make_call,
)
from .resolution import (
    RegistrationCache,
    ResolutionConfig,
    ResolutionError,
    UnsafeURIError,
    Verification,
    resolve_uri,
    verify_registration,
)
from .toolkit import ERC8004Toolkit

try:
    # Read from the installed distribution rather than duplicated here, so it
    # cannot drift from pyproject.toml -- a hardcoded string that disagrees
    # with what pip installed is worse than no string at all. Imported under
    # private names so `version` and `PackageNotFoundError` do not become part
    # of this package's surface by accident.
    __version__ = _version("langchain-erc8004")
except _PackageNotFoundError:  # a checkout that was never installed
    __version__ = "0.0.0.dev0"

__all__ = [
    "__version__",
    "ERC8004Toolkit",
    "KNOWN_NETWORKS",
    "ChainInfo",
    # Execution-plan machinery, mirrored across the sibling packages so a
    # consumer can build or inspect plans with the same helpers.
    "DEFAULT_GAS",
    "FALLBACK_GAS",
    "ROLE_ACTION",
    "GasConfig",
    "build_plan",
    "make_call",
    # The framework-agnostic core, for consumers who want the registries
    # without LangChain.
    "RegistryClient",
    "ERC8004Error",
    "RegistryNotConfigured",
    "AgentNotFound",
    # Agent references: the three ways an agent can be named, and the exact
    # `agentRegistry` string a registration file has to match.
    "AgentRef",
    "AgentRefError",
    "parse_agent_ref",
    "format_agent_ref",
    # Registration-file resolution and the join verification. Exported so a
    # consumer can verify a file it obtained some other way.
    "ResolutionConfig",
    "ResolutionError",
    "UnsafeURIError",
    "RegistrationCache",
    "Verification",
    "resolve_uri",
    "verify_registration",
    # Exported so a consumer can build or simulate calls against the same
    # trimmed ABIs this package uses, rather than re-deriving them.
    "IDENTITY_REGISTRY_ABI",
    "REPUTATION_REGISTRY_ABI",
    "VALIDATION_REGISTRY_ABI",
    # The canonical vanity addresses, identical across every chain of a class.
    "IDENTITY_MAINNET",
    "IDENTITY_TESTNET",
    "REPUTATION_MAINNET",
    "REPUTATION_TESTNET",
]
