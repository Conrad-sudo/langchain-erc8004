"""
Where the ERC-8004 registries live, per chain.

This table is unusually simple, because ERC-8004 deploys to vanity addresses
that are byte-identical across every deployment of the same class: one address
pair for mainnets, one for testnets, on all 24 chains each. So the per-chain
data is not an address at all -- it is a *name* and a *mainnet flag*, and the
flag is what selects the pair.

**Do not infer mainnet-vs-testnet from the chain id.** No rule works: Hedera is
295/296, Injective 1776/1439, 0G 16661/16602, SKALE 1187947933/324705682. The
flag is explicit per chain and must stay that way.

**An unknown chain is not fatal.** New chains get the same two addresses, so a
hardcoded table that rejects them is worse than useless. `addresses_for()`
returns None for an unregistered chain and the caller supplies the pair --
see client.RegistryClient, which raises only when neither source has one.

The Validation Registry is deliberately absent: it has a contract in the repo
and a section in the ERC, but **no canonical deployment on any chain**. Every
entry in the upstream README is a zero address. It is opt-in and
caller-supplied; see registries/validation.py.

Verification status: all 48 entries were run against live RPCs on 2026-08-17
(`scripts/verify_networks.py`). 44 passed outright; the rest are worth knowing
about:

  - **Soneium mainnet (1868) does not work.** Both registries report v1.0.0 and
    appear uninitialised: `name()`, `symbol()` and `ownerOf()` revert on the
    identity registry, as does `getIdentityRegistry()` on the reputation one.
    Only `owner()` and `getVersion()` answer. The addresses are correct and the
    entry is kept so the chain starts working the moment it is upgraded, but
    reads will fail there today. Soneium Minato (1946) is fine.
  - **Taiko Hoodi is 167013**, not the 167012 in the upstream Hardhat config.
  - **0G Galileo is 16602**, not the 16601 in its older documentation.
  - Injective (1776/1439), 0G (16661/16602) and Billions (45056/6913) are
    absent from the upstream config entirely; their chain ids were read from
    the endpoints and confirmed by a v2.0.0 registry at the expected address.
  - Three chains could not be reached from the verifying host at all (Polygon,
    Polygon Amoy, MegaETH mainnet -- DNS resolution failed, which looks like
    local egress filtering rather than dead endpoints). Their addresses are
    unverified here; re-run from a less restricted network to cover them.

Re-verify before every release; these are live upgradeable contracts.

**Pass your own `rpc_url`.** The endpoints below are free public gateways,
shared by every user of this package and offered with no availability
guarantee. They exist so `for_chain(8453)` works in one line while you are
trying the library out. Anything beyond that should supply its own endpoint and
treat the bundled value purely as a fallback.
"""

from dataclasses import dataclass

# The four canonical vanity addresses. Identical on every chain of their class;
# the leading 0x8004 is the ERC number, mined deterministically.
IDENTITY_MAINNET = "0x8004A169FB4a3325136EB29fA0ceB6D2e539a432"
IDENTITY_TESTNET = "0x8004A818BFB912233c491871b3d84c89A494BD9e"
REPUTATION_MAINNET = "0x8004BAa17C55a88189AE136b182e5fdA19dE9b63"
REPUTATION_TESTNET = "0x8004B663056A597Dffe9eCcC1965A193B7388713"

# What getVersion() returns on both registries as of 2026-08-17. These are UUPS
# proxies behind an owner-controlled implementation, so this is a snapshot, not
# a guarantee -- the client warns on a major-version drift rather than failing.
EXPECTED_VERSION_PREFIX = "2."


@dataclass(frozen=True)
class ChainInfo:
    """One registered chain.

    Attributes:
        name: Human-readable chain name, as the upstream README spells it.
        mainnet: Selects the address pair. Never inferred from the chain id.
        rpc_url: A free public endpoint. Bring your own for anything real.
    """

    name: str
    mainnet: bool
    rpc_url: str


KNOWN_NETWORKS: dict[int, ChainInfo] = {
    # -- Ethereum
    1: ChainInfo("Ethereum", True, "https://ethereum.publicnode.com"),
    11155111: ChainInfo(
        "Ethereum Sepolia", False, "https://ethereum-sepolia-rpc.publicnode.com"
    ),
    # -- Base
    8453: ChainInfo("Base", True, "https://mainnet.base.org"),
    84532: ChainInfo("Base Sepolia", False, "https://sepolia.base.org"),
    # -- Abstract
    2741: ChainInfo("Abstract", True, "https://api.mainnet.abs.xyz"),
    11124: ChainInfo("Abstract Testnet", False, "https://api.testnet.abs.xyz"),
    # -- Arbitrum
    42161: ChainInfo("Arbitrum One", True, "https://arb1.arbitrum.io/rpc"),
    421614: ChainInfo("Arbitrum Sepolia", False, "https://sepolia-rollup.arbitrum.io/rpc"),
    # -- Avalanche
    43114: ChainInfo("Avalanche", True, "https://api.avax.network/ext/bc/C/rpc"),
    43113: ChainInfo("Avalanche Fuji", False, "https://api.avax-test.network/ext/bc/C/rpc"),
    # -- BSC
    56: ChainInfo("BSC", True, "https://bsc-dataseed.binance.org"),
    97: ChainInfo("BSC Testnet", False, "https://bsc-testnet-rpc.publicnode.com"),
    # -- Celo
    42220: ChainInfo("Celo", True, "https://forno.celo.org"),
    11142220: ChainInfo("Celo Sepolia", False, "https://forno.celo-sepolia.celo-testnet.org"),
    # -- Gnosis (mainnet only upstream; Chiado has no deployment)
    100: ChainInfo("Gnosis", True, "https://rpc.gnosischain.com"),
    # -- GOAT (mainnet only upstream)
    2345: ChainInfo("GOAT Network", True, "https://rpc.goat.network"),
    # -- Linea
    59144: ChainInfo("Linea", True, "https://rpc.linea.build"),
    59141: ChainInfo("Linea Sepolia", False, "https://rpc.sepolia.linea.build"),
    # -- Mantle
    5000: ChainInfo("Mantle", True, "https://rpc.mantle.xyz"),
    5003: ChainInfo("Mantle Sepolia", False, "https://rpc.sepolia.mantle.xyz"),
    # -- MegaETH
    4326: ChainInfo("MegaETH", True, "https://alpha.megaeth.com/rpc"),
    6343: ChainInfo("MegaETH Testnet", False, "https://timothy.megaeth.com/rpc"),
    # -- Metis
    1088: ChainInfo("Metis Andromeda", True, "https://andromeda.metis.io/?owner=1088"),
    59902: ChainInfo("Metis Sepolia", False, "https://sepolia.metisdevops.link"),
    # -- Monad
    143: ChainInfo("Monad", True, "https://rpc.monad.xyz"),
    10143: ChainInfo("Monad Testnet", False, "https://testnet-rpc.monad.xyz"),
    # -- Optimism
    10: ChainInfo("Optimism", True, "https://mainnet.optimism.io"),
    11155420: ChainInfo("OP Sepolia", False, "https://sepolia.optimism.io"),
    # -- Polygon
    137: ChainInfo("Polygon", True, "https://polygon-rpc.com"),
    80002: ChainInfo("Polygon Amoy", False, "https://rpc-amoy.polygon.technology"),
    # -- Scroll
    534352: ChainInfo("Scroll", True, "https://rpc.scroll.io"),
    # Scroll's own sepolia-rpc.scroll.io answered "No nodes available" on
    # 2026-08-17; publicnode's mirror works.
    534351: ChainInfo("Scroll Sepolia", False, "https://scroll-sepolia-rpc.publicnode.com"),
    # -- SKALE Base
    1187947933: ChainInfo("SKALE Base", True, "https://skale-base.skalenodes.com/v1/base"),
    324705682: ChainInfo(
        "SKALE Base Sepolia",
        False,
        "https://base-sepolia-testnet.skalenodes.com/v1/jubilant-horrible-ancha",
    ),
    # -- Soneium
    1868: ChainInfo("Soneium", True, "https://rpc.soneium.org"),
    1946: ChainInfo("Soneium Minato", False, "https://rpc.minato.soneium.org"),
    # -- Taiko. Hoodi is 167013, not the 167012 the upstream Hardhat config
    # lists: rpc.hoodi.taiko.xyz self-reports 167013 and the testnet registry
    # answers getVersion() == "2.0.0" there. Verified live 2026-08-17.
    167000: ChainInfo("Taiko", True, "https://rpc.mainnet.taiko.xyz"),
    167013: ChainInfo("Taiko Hoodi", False, "https://rpc.hoodi.taiko.xyz"),
    # -- X Layer
    196: ChainInfo("X Layer", True, "https://rpc.xlayer.tech"),
    1952: ChainInfo("X Layer Testnet", False, "https://testrpc.xlayer.tech"),
    # -- Hedera (testnet only upstream)
    296: ChainInfo("Hedera Testnet", False, "https://testnet.hashio.io/api"),
    # -- Arc (testnet only upstream)
    5042002: ChainInfo("Arc Testnet", False, "https://rpc.testnet.arc.network"),
    # -- Billions. Chain ids verified live 2026-08-17; absent from the upstream
    # Hardhat config. The mainnet endpoint is the explorer's JSON-RPC proxy,
    # which is the only public one that answered.
    45056: ChainInfo("Billions", True, "https://explorer.billions.network/api/eth-rpc"),
    6913: ChainInfo("Billions Testnet", False, "https://rpc-testnet.billions.network"),
    # -- Injective EVM. Chain ids verified live 2026-08-17.
    1776: ChainInfo("Injective", True, "https://sentry.evm-rpc.injective.network"),
    1439: ChainInfo(
        "Injective Testnet", False, "https://k8s.testnet.json-rpc.injective.network"
    ),
    # -- 0G. Chain ids verified live 2026-08-17; Galileo is 16602, not 16601.
    16661: ChainInfo("0G", True, "https://evmrpc.0g.ai"),
    16602: ChainInfo("0G Galileo Testnet", False, "https://evmrpc-testnet.0g.ai"),
}


def addresses_for(chain_id: int) -> tuple[str, str] | None:
    """The (identity, reputation) registry pair for a registered chain.

    Returns None for an unregistered chain -- which is not an error. New chains
    reuse the same vanity addresses, so the caller supplies them explicitly and
    the package keeps working without a release. See client.RegistryClient.
    """
    chain = KNOWN_NETWORKS.get(chain_id)
    if chain is None:
        return None
    if chain.mainnet:
        return IDENTITY_MAINNET, REPUTATION_MAINNET
    return IDENTITY_TESTNET, REPUTATION_TESTNET


def chain_name(chain_id: int) -> str:
    """A readable chain name for error messages, falling back to the id."""
    chain = KNOWN_NETWORKS.get(chain_id)
    return chain.name if chain else f"chain {chain_id}"
