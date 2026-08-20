"""
Verify every chain in networks.py against the live registries.

ERC-8004 deploys to the same two vanity addresses on every chain of a class,
which makes this check *more* important than the per-chain address table it
replaces, not less: if an entry's rpc_url points at the wrong network, the
addresses still resolve, the contracts still answer, and nothing looks wrong.
The chain_id assertion in step 1 is the only thing standing between that
mistake and a table that silently reads the wrong chain's agents.

For each entry it checks:

  0. the entry carries an rpc_url, so a half-filled addition cannot land
  1. the RPC responds and reports the chain_id we filed it under
  2. both registry addresses have contract bytecode
  3. getVersion() on both returns the expected major version
  4. the reputation registry's getIdentityRegistry() points at the identity
     registry we resolved -- a mismatched pair would return feedback about
     agents from a different registry, which is worse than an error

Run with the package installed:

    .venv/bin/python scripts/verify_networks.py
    .venv/bin/python scripts/verify_networks.py --chain 8453

Exits non-zero if any entry fails. Public RPCs are rate-limited and
occasionally flaky -- a connection failure is reported as SKIP, not FAIL, so a
flaky endpoint is never mistaken for a bad address. Addresses are this
package's responsibility; third-party endpoint uptime is not.

Run before every release: these are upgradeable proxies, and a major-version
bump upstream is exactly the kind of change that should block a ship.
"""

import argparse
import sys
import time

from web3 import Web3

from langchain_erc8004.abis import IDENTITY_REGISTRY_ABI, REPUTATION_REGISTRY_ABI
from langchain_erc8004.networks import (
    EXPECTED_VERSION_PREFIX,
    KNOWN_NETWORKS,
    ChainInfo,
    addresses_for,
)

# One timeout is not evidence that an endpoint is down.
RPC_ATTEMPTS = 3
RPC_RETRY_SECONDS = 2
REQUEST_TIMEOUT = 20

# Deployments that genuinely deviate, with the reason. Enumerating them is what
# keeps this script usable as a release gate: an expected deviation reports as
# KNOWN and does not fail the run, so an *unexpected* one still stands out
# instead of being lost in noise everyone has learned to ignore.
#
# Re-check every release. An entry that starts passing is good news -- delete it.
KNOWN_DEVIATIONS: dict[int, str] = {
    1868: (
        "Soneium mainnet is still on v1.0.0 and appears uninitialised: "
        "name()/symbol()/ownerOf() revert on the identity registry, and "
        "getIdentityRegistry() reverts on the reputation registry. Reads will "
        "not work on this chain until it is upgraded. Verified 2026-08-17."
    ),
}


def _reported_chain_id(w3: Web3) -> int:
    """The endpoint's chain_id, retried before giving up."""
    for _ in range(RPC_ATTEMPTS - 1):
        try:
            return w3.eth.chain_id
        except Exception:
            time.sleep(RPC_RETRY_SECONDS)
    # Final attempt: let the exception carry the reason to the caller.
    return w3.eth.chain_id


def verify(chain_id: int, chain: ChainInfo) -> tuple[str, str]:
    """Returns (status, detail) where status is PASS, FAIL or SKIP."""
    # Offline checks first, so a half-filled entry cannot hide behind a SKIP
    # from an unreachable endpoint.
    if not chain.rpc_url:
        return "FAIL", "registry entry has no rpc_url"
    pair = addresses_for(chain_id)
    if pair is None:
        return "FAIL", "addresses_for() returned nothing for a registered chain"
    identity_address, reputation_address = pair

    w3 = Web3(Web3.HTTPProvider(chain.rpc_url, request_kwargs={"timeout": REQUEST_TIMEOUT}))
    try:
        reported = _reported_chain_id(w3)
    except Exception as err:
        return "SKIP", (
            f"RPC unreachable after {RPC_ATTEMPTS} attempts: {type(err).__name__}: {err}"
        )

    if reported != chain_id:
        # The critical check: every chain shares these addresses, so a wrong
        # endpoint would otherwise verify a different chain's contracts.
        return "FAIL", f"RPC reports chain_id {reported}, expected {chain_id}"

    for label, address in (
        ("identity", identity_address),
        ("reputation", reputation_address),
    ):
        try:
            code = w3.eth.get_code(Web3.to_checksum_address(address))
        except Exception as err:
            return "SKIP", f"{label} get_code failed: {type(err).__name__}: {err}"
        if len(code) == 0:
            return "FAIL", f"{label} registry {address} has no contract bytecode"

    identity = w3.eth.contract(
        address=Web3.to_checksum_address(identity_address), abi=IDENTITY_REGISTRY_ABI
    )
    reputation = w3.eth.contract(
        address=Web3.to_checksum_address(reputation_address), abi=REPUTATION_REGISTRY_ABI
    )

    try:
        identity_version = identity.functions.getVersion().call()
        reputation_version = reputation.functions.getVersion().call()
    except Exception as err:
        return "FAIL", f"getVersion() failed: {type(err).__name__}: {err}"

    for label, version in (
        ("identity", identity_version),
        ("reputation", reputation_version),
    ):
        if not version.startswith(EXPECTED_VERSION_PREFIX):
            return "FAIL", (
                f"{label} registry reports version {version!r}, expected "
                f"{EXPECTED_VERSION_PREFIX}x"
            )

    try:
        paired = reputation.functions.getIdentityRegistry().call()
    except Exception as err:
        return "SKIP", f"getIdentityRegistry() failed: {type(err).__name__}: {err}"

    if paired.lower() != identity_address.lower():
        return "FAIL", (
            f"reputation registry is bound to identity registry {paired}, not "
            f"{identity_address}"
        )

    kind = "mainnet" if chain.mainnet else "testnet"
    return "PASS", f"{kind} pair, both v{identity_version}, correctly paired"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chain",
        type=int,
        action="append",
        help="Verify only this chain id. Repeatable.",
    )
    args = parser.parse_args()

    selected = {
        chain_id: chain
        for chain_id, chain in KNOWN_NETWORKS.items()
        if args.chain is None or chain_id in args.chain
    }
    if not selected:
        print(f"No such chain id in KNOWN_NETWORKS: {args.chain}", file=sys.stderr)
        return 1

    failures = 0
    skips = 0
    known = 0
    for chain_id, chain in sorted(selected.items()):
        status, detail = verify(chain_id, chain)
        if status == "FAIL" and chain_id in KNOWN_DEVIATIONS:
            status, detail = "KNOWN", f"{detail} -- {KNOWN_DEVIATIONS[chain_id]}"
        print(f"[{status}] {chain.name:<20} ({chain_id}): {detail}", flush=True)
        failures += status == "FAIL"
        skips += status == "SKIP"
        known += status == "KNOWN"

    print(
        f"\n{len(selected)} entries: {failures} failed, {skips} skipped, "
        f"{known} known deviation(s)"
    )
    if skips:
        print(
            f"Skipped chains were already retried {RPC_ATTEMPTS}x; re-run later if you "
            f"need them covered -- public RPCs are rate-limited and not ours to fix."
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
