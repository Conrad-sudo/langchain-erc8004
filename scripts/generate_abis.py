"""
Regenerate langchain_erc8004/abis.py from the compiled contract artifacts.

The source of truth is a compiler artifact, **not** any hand-written .sol
interface. A consumer-side interface (session-key-infra's
IReputationRegistry.sol, say) is maintained for one app's needs and drifts; the
artifact is what was actually compiled.

    .venv/bin/python scripts/generate_abis.py
    .venv/bin/python scripts/generate_abis.py --contracts ../erc-8004-contracts

**Two sources are merged, because neither is complete on its own.** Verified
2026-08-17 by diffing them:

  * `abis/*Upgradeable.json` (this repo, the default) are full Hardhat build
    artifacts. They carry `isAuthorizedOrOwner` -- which the self-feedback
    preflight cannot be written without -- but drop the three
    `ECDSAInvalidSignature*` custom errors.
  * `erc-8004-contracts/abis/*.json` carries those ECDSA errors, which is how a
    malformed `setAgentWallet` signature gets a readable name instead of an
    undecodable revert blob, but omits `isAuthorizedOrOwner` entirely.

So `--contracts` is optional and additive: entries are merged by canonical
signature and the union is trimmed. Passing it produces a strictly more
complete ABI; omitting it still produces a working one, minus ECDSA error
decoding. The generator refuses to write a file missing anything whitelisted,
so a source that quietly regresses fails the build rather than the runtime.

Trimming is by *name*, so all three `register` overloads survive as one entry --
web3 disambiguates them by argument count.
"""

import argparse
import json
import pprint
import sys
from pathlib import Path
from typing import Any

# Repo-local artifacts, used whether or not --contracts is given.
DEFAULT_ARTIFACTS = Path("abis")

# Name-keyed whitelist per contract. Overloads are kept together by name.
KEEP: dict[str, dict[str, set[str]]] = {
    "IdentityRegistry": {
        "functions": {
            # ERC-8004 surface
            "register",
            "getMetadata",
            "setMetadata",
            "setAgentURI",
            "getAgentWallet",
            "setAgentWallet",
            "unsetAgentWallet",
            "getVersion",
            # The self-feedback preflight (§8.3) is built on this: giveFeedback
            # reverts for the agent's owner *and* its operators, so it has to
            # be checked before calldata is built. Present only in the
            # repo-local artifact -- the contracts-repo copy omits it.
            "isAuthorizedOrOwner",
            # Read back the EIP-712 domain rather than trusting a constant when
            # building setAgentWallet typed data.
            "eip712Domain",
            # Inherited ERC-721, limited to what this package reads or writes.
            # Deliberately absent: approve, setApprovalForAll, transferFrom --
            # this package never manages approvals on an agent's behalf.
            "ownerOf",
            "tokenURI",
            "balanceOf",
            "getApproved",
            "isApprovedForAll",
            "safeTransferFrom",
        },
        "events": {"Registered", "MetadataSet", "URIUpdated", "Transfer"},
        "errors": {
            # The single most common failure in the package: every read keyed
            # by agentId reverts with this when the agent was never registered.
            "ERC721NonexistentToken",
            # How a malformed setAgentWallet signature reverts. Named here so
            # it reaches the caller as "invalid signature length" rather than
            # a raw selector -- the signature is supplied by the caller, so
            # this is a mistake a user can actually act on.
            "ECDSAInvalidSignature",
            "ECDSAInvalidSignatureLength",
            "ECDSAInvalidSignatureS",
            # An agent is an ERC-721 token, so registering and transferring go
            # through _safeMint/safeTransferFrom and revert with these. The
            # one that matters is ERC721InvalidReceiver: a smart-contract
            # account that does not answer onERC721Received cannot hold an
            # agent at all, and without the name that arrives as four bytes of
            # hex from a contract the caller has never heard of.
            "ERC721InvalidReceiver",
            "ERC721InsufficientApproval",
            "ERC721IncorrectOwner",
        },
    },
    "ReputationRegistry": {
        "functions": {
            "giveFeedback",
            "revokeFeedback",
            "appendResponse",
            "readFeedback",
            "readAllFeedback",
            "getSummary",
            "getClients",
            "getLastIndex",
            "getResponseCount",
            "getIdentityRegistry",
            "getVersion",
        },
        "events": {"NewFeedback", "FeedbackRevoked", "ResponseAppended"},
        # Reputation guards with require(string) rather than custom errors.
        "errors": set(),
    },
    "ValidationRegistry": {
        "functions": {
            "validationRequest",
            "validationResponse",
            "getValidationStatus",
            "getSummary",
            "getAgentValidations",
            "getValidatorRequests",
            "getIdentityRegistry",
            "getVersion",
        },
        "events": {"ValidationRequest", "ValidationResponse"},
        "errors": set(),
    },
}

# Filenames each contract may appear under, newest-first. Hardhat build
# artifacts wrap the ABI in an object; the contracts repo ships bare arrays.
# Both are handled by load_abi().
SOURCE_FILENAMES = {
    "IdentityRegistry": ("IdentityRegistryUpgradeable.json", "IdentityRegistry.json"),
    "ReputationRegistry": (
        "ReputationRegistryUpgradeable.json",
        "ReputationRegistry.json",
    ),
    "ValidationRegistry": (
        "ValidationRegistryUpgradeable.json",
        "ValidationRegistry.json",
    ),
}

CONSTANT_NAMES = {
    "IdentityRegistry": "IDENTITY_REGISTRY_ABI",
    "ReputationRegistry": "REPUTATION_REGISTRY_ABI",
    "ValidationRegistry": "VALIDATION_REGISTRY_ABI",
}

HEADER = '''"""
Trimmed ABIs for the three ERC-8004 registries.

GENERATED FILE -- do not edit by hand. Regenerate with:

    .venv/bin/python scripts/generate_abis.py --contracts ../erc-8004-contracts

Source: the compiled build artifacts in this repo's abis/, merged with the
erc-8004-contracts artifacts when that checkout is available, then trimmed to
the surface this package uses. Neither source is complete alone -- see
scripts/generate_abis.py for which entries come from where, and for the
whitelist itself.

Custom errors are kept so the surface is documented and consumers can decode
a revert themselves:

  * `ERC721NonexistentToken(uint256)` -- an unregistered agentId, the most
    common failure in this package.
  * `ECDSAInvalidSignature*` -- a malformed setAgentWallet signature.

Note what the ABI entry does *not* buy you: verified against Base mainnet on
2026-08-17, web3 v7 raises ContractCustomError carrying the raw, undecoded
payload whether or not the error is in the ABI. client.is_nonexistent_token()
matches the selector by hand for exactly that reason.

The `cast` is load-bearing for type checking, not a shrug: a heterogeneous list
of ABI dict literals cannot be inferred into eth_typing's ABIElement union, but
the shape is guaranteed upstream -- these come from compiled artifacts, the
generator refuses to write an incomplete one, and tests/test_abis.py asserts
web3 itself accepts each constant.
"""

from typing import cast

from eth_typing import ABI

'''


def load_abi(path: Path) -> list[dict[str, Any]]:
    """The ABI array, from either a Hardhat build artifact or a bare ABI file."""
    data = json.loads(path.read_text())
    return data["abi"] if isinstance(data, dict) else data


def signature(entry: dict[str, Any]) -> str:
    """A canonical identity for an ABI entry, used to merge sources.

    Includes the full input types, expanded through tuple components, so the
    three `register` overloads stay distinct and a struct argument cannot
    collide with a differently-shaped one of the same arity.
    """
    parts = []
    for arg in entry.get("inputs") or []:
        if arg["type"].startswith("tuple"):
            inner = ",".join(component["type"] for component in arg.get("components", []))
            parts.append(arg["type"].replace("tuple", f"({inner})", 1))
        else:
            parts.append(arg["type"])
    return f"{entry.get('type')} {entry.get('name', '')}({','.join(parts)})"


def merge_sources(contract: str, directories: list[Path]) -> tuple[list[dict], list[Path]]:
    """Union every available artifact for one contract, first source winning.

    Neither available source is complete on its own -- see the module docstring
    -- so this takes the union rather than picking one. Identical entries
    dedupe by signature; a genuine conflict is impossible here because both
    sources compile the same contract.
    """
    merged: dict[str, dict[str, Any]] = {}
    used: list[Path] = []
    for directory in directories:
        for filename in SOURCE_FILENAMES[contract]:
            path = directory / filename
            if not path.is_file():
                continue
            used.append(path)
            for entry in load_abi(path):
                merged.setdefault(signature(entry), entry)
            break  # one file per directory per contract
    return list(merged.values()), used


def trim(abi: list[dict[str, Any]], keep: dict[str, set[str]]) -> list[dict[str, Any]]:
    """Filter an ABI to the whitelisted functions, events and errors."""
    wanted = {
        "function": keep["functions"],
        "event": keep["events"],
        "error": keep["errors"],
    }
    return [
        entry for entry in abi if entry.get("name") in wanted.get(entry.get("type", ""), set())
    ]


def check_complete(
    kept: list[dict[str, Any]], keep: dict[str, set[str]]
) -> list[tuple[str, str]]:
    """(kind, name) pairs asked for but not found -- i.e. a stale artifact."""
    found = {(entry["type"], entry["name"]) for entry in kept}
    missing = []
    for kind, names in (
        ("function", keep["functions"]),
        ("event", keep["events"]),
        ("error", keep["errors"]),
    ):
        for wanted in sorted(names):
            if (kind, wanted) not in found:
                missing.append((kind, wanted))
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=DEFAULT_ARTIFACTS,
        help="Directory of build artifacts in this repo (default: abis/).",
    )
    parser.add_argument(
        "--contracts",
        type=Path,
        default=None,
        help=(
            "Optional checkout of erc-8004/erc-8004-contracts, merged in "
            "additively. Supplies the ECDSA error entries the repo-local "
            "artifacts omit."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("langchain_erc8004/abis.py"),
        help="Where to write the generated module.",
    )
    args = parser.parse_args()

    directories = [args.artifacts]
    if args.contracts is not None:
        directories.append(args.contracts / "abis")
    missing_dirs = [d for d in directories if not d.is_dir()]
    if missing_dirs:
        for directory in missing_dirs:
            print(f"Not a directory: {directory}", file=sys.stderr)
        return 1

    chunks = [HEADER]
    unresolved: list[str] = []

    for contract, keep in KEEP.items():
        abi, used = merge_sources(contract, directories)
        if not used:
            names = " or ".join(SOURCE_FILENAMES[contract])
            print(f"No artifact for {contract} ({names}) in any source", file=sys.stderr)
            return 1

        kept = trim(abi, keep)
        unresolved += [
            f"{contract}.{name} ({kind})" for kind, name in check_complete(kept, keep)
        ]

        body = pprint.pformat(kept, indent=1, width=88, sort_dicts=False)
        chunks.append(f'{CONSTANT_NAMES[contract]}: ABI = cast("ABI", {body})\n')
        sources = ", ".join(str(p) for p in used)
        print(f"{contract}: {len(kept)} entries from {sources}")

    if unresolved:
        # Refuse to write a silently-incomplete ABI: a call that encodes fine
        # but has no matching deployed function fails at a far worse moment.
        print("\nWhitelisted but absent from the artifacts:", file=sys.stderr)
        for item in unresolved:
            print(f"  - {item}", file=sys.stderr)
        print(
            "Either the contracts moved or the whitelist is wrong. "
            "Verify on-chain before adding to EXTRA_ENTRIES.",
            file=sys.stderr,
        )
        return 1

    args.out.write_text("\n\n".join(chunks))
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
