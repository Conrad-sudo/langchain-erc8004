"""
Integrity of the generated ABIs.

abis.py is generated from the canonical contract artifacts, so these do not
re-check the artifacts' content -- they check that the trim kept everything the
package calls, that web3 accepts the result, and that the two entries which do
*not* come from the artifacts are present and correct.
"""

from typing import Any, cast

import pytest
from eth_typing import ABI
from eth_utils.abi import function_signature_to_4byte_selector
from web3 import Web3

from langchain_erc8004.abis import (
    IDENTITY_REGISTRY_ABI,
    REPUTATION_REGISTRY_ABI,
    VALIDATION_REGISTRY_ABI,
)

DUMMY = "0x" + "11" * 20

# Every external this package calls, per registry. If a name here disappears
# from the artifacts, the generator fails first -- this is the second net, for
# the case where someone edits abis.py by hand instead of regenerating.
IDENTITY_FUNCTIONS = {
    "register",
    "getMetadata",
    "setMetadata",
    "setAgentURI",
    "getAgentWallet",
    "setAgentWallet",
    "unsetAgentWallet",
    "isAuthorizedOrOwner",
    "getVersion",
    "eip712Domain",
    "ownerOf",
    "tokenURI",
    "balanceOf",
    "getApproved",
    "isApprovedForAll",
    "safeTransferFrom",
}
REPUTATION_FUNCTIONS = {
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
}
VALIDATION_FUNCTIONS = {
    "validationRequest",
    "validationResponse",
    "getValidationStatus",
    "getSummary",
    "getAgentValidations",
    "getValidatorRequests",
    "getIdentityRegistry",
    "getVersion",
}


def entries(abi: ABI) -> list[dict[str, Any]]:
    """ABI elements as plain dicts.

    eth_typing models an ABI as a union of TypedDicts, so `entry["inputs"]` is
    a type error on the members that do not declare it. These tests inspect the
    data generically; casting once here keeps every assertion below readable.
    """
    return cast(list[dict[str, Any]], list(abi))


def names(abi: ABI, kind: str) -> set[str]:
    return {e["name"] for e in entries(abi) if e.get("type") == kind}


@pytest.mark.parametrize(
    ("abi", "expected"),
    [
        (IDENTITY_REGISTRY_ABI, IDENTITY_FUNCTIONS),
        (REPUTATION_REGISTRY_ABI, REPUTATION_FUNCTIONS),
        (VALIDATION_REGISTRY_ABI, VALIDATION_FUNCTIONS),
    ],
)
def test_every_called_function_is_present(abi, expected):
    assert expected <= names(abi, "function")


@pytest.mark.parametrize(
    "abi", [IDENTITY_REGISTRY_ABI, REPUTATION_REGISTRY_ABI, VALIDATION_REGISTRY_ABI]
)
def test_web3_accepts_the_abi(abi):
    # Contract construction validates the ABI's shape offline. A malformed
    # entry would otherwise surface on the first call, on a live chain.
    contract = Web3().eth.contract(address=Web3.to_checksum_address(DUMMY), abi=abi)
    assert contract.functions.getVersion


def test_events_this_package_decodes_are_present():
    # Registered carries the agentId that register() cannot return to a plan;
    # NewFeedback carries the feedbackURI that is emitted but never stored.
    assert {"Registered", "MetadataSet", "URIUpdated", "Transfer"} <= names(
        IDENTITY_REGISTRY_ABI, "event"
    )
    assert {"NewFeedback", "FeedbackRevoked", "ResponseAppended"} <= names(
        REPUTATION_REGISTRY_ABI, "event"
    )
    assert {"ValidationRequest", "ValidationResponse"} <= names(
        VALIDATION_REGISTRY_ABI, "event"
    )


def test_nonexistent_token_error_is_declared():
    """The most common failure in the package, and the selector we match on.

    Every read keyed by agentId reverts with this when the agent was never
    registered. web3 v7 hands it over undecoded regardless of the ABI, so
    client.is_nonexistent_token() matches this selector directly -- if it ever
    changed, that detection would silently stop working and every missing
    agent would surface as a hex blob again.
    """
    errors = names(IDENTITY_REGISTRY_ABI, "error")
    assert "ERC721NonexistentToken" in errors
    selector = function_signature_to_4byte_selector("ERC721NonexistentToken(uint256)")
    assert "0x" + selector.hex() == "0x7e273289"


def test_signature_errors_are_decodable():
    """A malformed setAgentWallet signature must name its fault.

    The caller supplies that signature, so "invalid signature length" is
    something they can act on and a bare selector is not. These come from the
    contracts-repo artifact only -- the repo-local build artifact omits them.
    """
    errors = names(IDENTITY_REGISTRY_ABI, "error")
    assert {
        "ECDSAInvalidSignature",
        "ECDSAInvalidSignatureLength",
        "ECDSAInvalidSignatureS",
    } <= errors


def test_is_authorized_or_owner_is_present():
    """Present in only one of the two ABI sources, and required by §8.3.

    Verified live on Base mainnet 2026-08-17. The self-feedback preflight
    cannot be written without it, so its loss would be silent and expensive:
    every give_feedback would build calldata that is guaranteed to revert.
    This test has already caught one regeneration that dropped it.
    """
    entry = next(
        e
        for e in entries(IDENTITY_REGISTRY_ABI)
        if e.get("type") == "function" and e.get("name") == "isAuthorizedOrOwner"
    )
    assert [i["type"] for i in entry["inputs"]] == ["address", "uint256"]
    assert [o["type"] for o in entry["outputs"]] == ["bool"]
    assert entry["stateMutability"] == "view"


def test_all_three_register_overloads_survive():
    # register(), register(string), register(string, MetadataEntry[]) -- the
    # tool collapses them into one entry point, so all three must be encodable.
    overloads = [
        e
        for e in entries(IDENTITY_REGISTRY_ABI)
        if e.get("type") == "function" and e.get("name") == "register"
    ]
    assert sorted(len(e["inputs"]) for e in overloads) == [0, 1, 2]


def test_approval_writes_are_not_exposed():
    """This package never manages approvals on an agent owner's behalf.

    transfer_agent uses safeTransferFrom and nothing else. Keeping approve /
    setApprovalForAll out of the ABI means a future tool cannot casually
    encode one: granting an operator over an agent NFT hands over the ability
    to change its URI and metadata.
    """
    functions = names(IDENTITY_REGISTRY_ABI, "function")
    assert "approve" not in functions
    assert "setApprovalForAll" not in functions
    assert "transferFrom" not in functions
