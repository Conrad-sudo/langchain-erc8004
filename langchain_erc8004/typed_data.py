"""
EIP-712 for `setAgentWallet` -- the one signature this package prepares.

Binding an agent to an operational wallet takes two parties. The *owner* sends
the transaction, and the *wallet being bound* signs a message consenting to it.
That split is the whole point: without it anyone could name someone else's
address as their agent's wallet.

This module builds the message and computes its digest. It never signs, and it
never asks for a key.

Four details from IdentityRegistryUpgradeable that are easy to get wrong, all
verified against the source and all covered by tests:

  * **The signer is `newWallet`, not the owner.** The natural assumption is
    backwards, and the resulting transaction reverts with `"invalid wallet
    sig"` after the fee is spent. build_agent_wallet_typed_data says who must
    sign, and set_agent_wallet recovers the signature and names the mistake
    before building any calldata.
  * **`owner` is part of the signed struct** and comes from `ownerOf(agentId)`.
    Read on-chain, never accepted as an argument -- a caller-supplied owner
    that is merely stale produces a signature over a struct the contract will
    not reconstruct.
  * **The deadline window is five minutes**, checked as
    `block.timestamp <= deadline <= block.timestamp + 5 minutes`. Both bounds
    are against *chain* time. Deriving a deadline from the local clock means a
    few minutes of host skew silently produces "expired" or "deadline too
    far", so the chain's latest block timestamp is what this reads.
  * **ECDSA first, then ERC-1271.** The contract tries `tryRecover` and falls
    back to a `isValidSignature` staticcall against `newWallet`, so a
    smart-contract wallet can consent too -- and its "signature" is whatever
    that contract accepts, not necessarily 65 bytes. That staticcall is not
    the registry's private business: erc1271_accepts makes the same one from
    here, so a wallet that will reject the signature says so before a fee is
    spent rather than after.

The digest is assembled here rather than delegated, mirroring the Solidity line
for line, so it can be checked against a hand-computed vector. tests also
cross-check it against eth_account's independent implementation.
"""

from __future__ import annotations

from typing import Any, cast

from eth_abi.abi import encode as abi_encode
from eth_typing import ABI, HexStr
from web3 import Web3

from .agents import AgentRef
from .client import ERC8004Error, RegistryClient, is_nonexistent_token

# EIP712("ERC8004IdentityRegistry", "1") in the registry's initializer. Read
# back from eip712Domain() at build time rather than trusted -- these are UUPS
# proxies and an upgrade could change them -- but kept here as the expected
# value, so a drift is noticed rather than silently signed over.
EXPECTED_DOMAIN_NAME = "ERC8004IdentityRegistry"
EXPECTED_DOMAIN_VERSION = "1"

AGENT_WALLET_SET_TYPE = (
    "AgentWalletSet(uint256 agentId,address newWallet,address owner,uint256 deadline)"
)
EIP712_DOMAIN_TYPE = (
    "EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)"
)

# MAX_DEADLINE_DELAY in the contract. A deadline further out than this reverts
# with "deadline too far", which is the opposite of the failure people expect.
MAX_DEADLINE_DELAY = 300

# Default headroom: far enough to sign and submit, comfortably inside the cap.
DEFAULT_DEADLINE_HEADROOM = 240

# Below this many seconds left, a signature will very likely expire in flight.
TIGHT_DEADLINE = 30

# r, s, v. ERC-1271 signatures are arbitrary-length, so this is a hint, not a rule.
ECDSA_SIGNATURE_BYTES = 65

# EIP-7702 delegation designator: an EOA that has delegated its code has
# `0xef0100 ‖ address` at its address -- 23 bytes that are not a contract.
#
# This matters because "has code" is the obvious test for "is a smart-contract
# wallet", and for a 7702 account it gives the wrong answer. The registry's own
# comment is explicit that ECDSA covers "EOAs + EIP-7702 delegated EOAs", so a
# delegated account still signs with its own key. Found by live probing on
# Base, where a throwaway test address turned out to carry a delegation and a
# deliberately-wrong signature was waved through as "might be ERC-1271".
EIP7702_DESIGNATOR = b"\xef\x01\x00"


# ERC-1271's own answer for "yes": bytes4(keccak("isValidSignature(bytes32,bytes)")).
# Anything else, including a bare zero word, means no.
ERC1271_MAGIC_VALUE = bytes.fromhex("1626ba7e")

ERC1271_ABI: ABI = cast(
    "ABI",
    [
        {
            "type": "function",
            "name": "isValidSignature",
            "stateMutability": "view",
            "inputs": [
                {"name": "hash", "type": "bytes32"},
                {"name": "signature", "type": "bytes"},
            ],
            "outputs": [{"name": "magicValue", "type": "bytes4"}],
        }
    ],
)


def erc1271_accepts(
    client: RegistryClient, wallet: str, digest: bytes, signature: bytes
) -> bool | None:
    """Ask a wallet contract whether it accepts this signature. Three-state.

    True/False when the wallet answers, None when it cannot be asked -- the
    staticcall reverted, or returned something that is not a bytes4. Only the
    third case is genuinely undecidable, and conflating it with False would
    lock out wallets that revert on rejection instead of returning a value.

    The registry runs exactly this staticcall (via SignatureChecker), so a
    False here is a transaction that will revert with "invalid wallet sig"
    once the fee is spent.
    """
    try:
        returned = (
            client.w3.eth.contract(address=Web3.to_checksum_address(wallet), abi=ERC1271_ABI)
            .functions.isValidSignature(digest, signature)
            .call()
        )
    # Deliberately broad: this is an arbitrary address running arbitrary code.
    # A revert, a fallback returning nothing, a non-contract, a decode failure
    # deep in eth_abi -- every one of them means the same thing here, which is
    # "no answer", and none of them should stop a plan being built.
    except Exception:
        return None
    return bytes(returned) == ERC1271_MAGIC_VALUE


def digest_of(typed_data: dict[str, Any]) -> bytes:
    """The 32 bytes a signer signs, recomputed from the prepared typed data.

    Taken from the message rather than from the caller's arguments, so the
    digest checked against ERC-1271 is provably the one the signature was
    solicited over.
    """
    domain = typed_data["domain"]
    message = typed_data["message"]
    return agent_wallet_digest(
        agent_id=message["agentId"],
        new_wallet=message["newWallet"],
        owner=message["owner"],
        deadline=message["deadline"],
        chain_id=domain["chainId"],
        verifying_contract=domain["verifyingContract"],
        name=domain["name"],
        version=domain["version"],
    )


def code_kind(code: bytes) -> str:
    """What code at an address means for signature checking.

    "eoa" -- no code, so ECDSA is the only path and a mismatch is fatal.
    "delegated" -- EIP-7702, signs by ECDSA, but its delegate could also
        answer isValidSignature, so a mismatch is doubtful rather than certain.
    "contract" -- only the contract itself can judge its signature.
    """
    if not code:
        return "eoa"
    if bytes(code).startswith(EIP7702_DESIGNATOR):
        return "delegated"
    return "contract"


class TypedDataError(ERC8004Error):
    """The typed data could not be built, or would not be accepted as built."""


def _type_hash(signature: str) -> bytes:
    return Web3.keccak(text=signature)


def domain_separator(name: str, version: str, chain_id: int, verifying_contract: str) -> bytes:
    """keccak256 over the EIP-712 domain, as `_hashTypedDataV4` computes it."""
    return Web3.keccak(
        abi_encode(
            ["bytes32", "bytes32", "bytes32", "uint256", "address"],
            [
                _type_hash(EIP712_DOMAIN_TYPE),
                Web3.keccak(text=name),
                Web3.keccak(text=version),
                chain_id,
                Web3.to_checksum_address(verifying_contract),
            ],
        )
    )


def agent_wallet_struct_hash(
    agent_id: int, new_wallet: str, owner: str, deadline: int
) -> bytes:
    """keccak256 over the AgentWalletSet struct, field order as the contract's."""
    return Web3.keccak(
        abi_encode(
            ["bytes32", "uint256", "address", "address", "uint256"],
            [
                _type_hash(AGENT_WALLET_SET_TYPE),
                agent_id,
                Web3.to_checksum_address(new_wallet),
                Web3.to_checksum_address(owner),
                deadline,
            ],
        )
    )


def agent_wallet_digest(
    *,
    agent_id: int,
    new_wallet: str,
    owner: str,
    deadline: int,
    chain_id: int,
    verifying_contract: str,
    name: str = EXPECTED_DOMAIN_NAME,
    version: str = EXPECTED_DOMAIN_VERSION,
) -> bytes:
    """The 32 bytes the wallet actually signs: `keccak(0x1901 ‖ domain ‖ struct)`."""
    return Web3.keccak(
        b"\x19\x01"
        + domain_separator(name, version, chain_id, verifying_contract)
        + agent_wallet_struct_hash(agent_id, new_wallet, owner, deadline)
    )


def read_domain(client: RegistryClient) -> tuple[str, str, list[str]]:
    """The registry's live EIP-712 domain, with a warning if it has drifted.

    Read rather than assumed: the registry is a UUPS proxy, so its
    implementation -- and with it the domain the signature is checked against --
    can change under this package. Signing over a stale domain produces a
    signature that recovers to nothing, which is a confusing way to find out.

    Falls back to the expected constants if the call fails, since an older
    proxy may not expose eip712Domain() at all.
    """
    warnings: list[str] = []
    try:
        fields = client.identity.functions.eip712Domain().call()
    except Exception:
        return (
            EXPECTED_DOMAIN_NAME,
            EXPECTED_DOMAIN_VERSION,
            [
                "Could not read eip712Domain() from the registry, so the expected "
                f"domain ({EXPECTED_DOMAIN_NAME!r}, version "
                f"{EXPECTED_DOMAIN_VERSION!r}) was assumed. If the registry has been "
                "upgraded to a different domain, this signature will not verify."
            ],
        )

    # (bytes1 fields, string name, string version, uint256 chainId,
    #  address verifyingContract, bytes32 salt, uint256[] extensions)
    name, version, chain_id, verifying = fields[1], fields[2], int(fields[3]), fields[4]
    if name != EXPECTED_DOMAIN_NAME or version != EXPECTED_DOMAIN_VERSION:
        warnings.append(
            f"The registry reports EIP-712 domain ({name!r}, version {version!r}); "
            f"this package was written against ({EXPECTED_DOMAIN_NAME!r}, version "
            f"{EXPECTED_DOMAIN_VERSION!r}). The registry's own values are being used, "
            f"but check for a package update -- an upgrade changed something."
        )
    if chain_id != client.chain_id:
        warnings.append(
            f"The registry's EIP-712 domain claims chain {chain_id}, but this client "
            f"is on chain {client.chain_id}. A signature built for one will not "
            f"verify on the other."
        )
    if Web3.to_checksum_address(verifying) != client.identity_registry:
        warnings.append(
            f"The registry's EIP-712 domain names verifyingContract {verifying}, not "
            f"{client.identity_registry}. That is where the signature will be checked."
        )
    return name, version, warnings


def chain_time(client: RegistryClient) -> int:
    """The latest block's timestamp.

    Not `time.time()`. Both deadline bounds are compared against
    `block.timestamp` on-chain, so a host clock a few minutes fast produces
    "deadline too far" and one a few minutes slow produces "expired" -- from a
    caller who did nothing wrong and has no way to see why.
    """
    block = client.w3.eth.get_block("latest")
    # web3 types `timestamp` as optional because a pending block has none;
    # "latest" is always mined, so this is only a checker concern.
    timestamp = block.get("timestamp")
    if timestamp is None:
        raise TypedDataError(
            "The chain's latest block reported no timestamp, so the deadline window "
            "cannot be derived. Pass `deadline` explicitly, or use a different node."
        )
    return int(timestamp)


def _owner_of(client: RegistryClient, ref: AgentRef) -> str:
    try:
        return Web3.to_checksum_address(client.identity.functions.ownerOf(ref.agent_id).call())
    except Exception as err:
        if is_nonexistent_token(err):
            raise client.missing_agent(ref.agent_id) from err
        raise


def check_deadline(deadline: int, now: int) -> list[str]:
    """Warnings about a deadline, or an error if the chain would reject it."""
    if deadline < now:
        raise TypedDataError(
            f"The deadline {deadline} is already in the past -- the chain's latest "
            f"block is at {now}. setAgentWallet reverts with 'expired'. Deadlines "
            f"here are measured in chain time, not your system clock."
        )
    if deadline > now + MAX_DEADLINE_DELAY:
        raise TypedDataError(
            f"The deadline {deadline} is {deadline - now} seconds ahead of the "
            f"chain's latest block, and setAgentWallet rejects anything more than "
            f"{MAX_DEADLINE_DELAY} seconds out with 'deadline too far'. This is a "
            f"deliberately short window: sign and submit promptly rather than "
            f"preparing the signature in advance."
        )
    remaining = deadline - now
    if remaining < TIGHT_DEADLINE:
        return [
            f"Only {remaining} seconds are left before this deadline. Signing and "
            f"submitting will probably not fit -- build it again with more headroom."
        ]
    return []


def build_agent_wallet_typed_data(
    client: RegistryClient,
    agent: int | str,
    new_wallet: str,
    *,
    deadline: int | None = None,
    agent_id: int | str | None = None,
) -> dict[str, Any]:
    """The EIP-712 message the *new wallet* must sign to be bound to an agent.

    Not a plan: nothing here is a transaction. Hand the returned `typed_data`
    to the new wallet to sign, then pass the signature to set_agent_wallet
    along with the same deadline.

    Returns a dict carrying the typed data, the digest, the address that must
    sign it, and how long it stays valid.

    Raises:
        TypedDataError: If the wallet is the zero address, or the deadline
            falls outside the chain's five-minute window.
        AgentNotFound: If the agent was never registered.
    """
    from .registries.identity import resolve_ref

    ref = resolve_ref(client, agent, agent_id)
    try:
        wallet = Web3.to_checksum_address(new_wallet)
    except (ValueError, TypeError) as err:
        raise TypedDataError(f"{new_wallet!r} is not a valid Ethereum address.") from err
    if int(wallet, 16) == 0:
        raise TypedDataError(
            "The zero address cannot be an agent wallet -- the registry rejects it "
            "with 'bad wallet'. To remove a wallet, use unset_agent_wallet."
        )

    owner = _owner_of(client, ref)
    now = chain_time(client)
    if deadline is None:
        deadline = now + DEFAULT_DEADLINE_HEADROOM
    deadline = int(deadline)
    warnings = check_deadline(deadline, now)

    name, version, domain_warnings = read_domain(client)
    warnings.extend(domain_warnings)

    typed_data = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "AgentWalletSet": [
                {"name": "agentId", "type": "uint256"},
                {"name": "newWallet", "type": "address"},
                {"name": "owner", "type": "address"},
                {"name": "deadline", "type": "uint256"},
            ],
        },
        "primaryType": "AgentWalletSet",
        "domain": {
            "name": name,
            "version": version,
            "chainId": client.chain_id,
            "verifyingContract": client.identity_registry,
        },
        "message": {
            "agentId": ref.agent_id,
            "newWallet": wallet,
            "owner": owner,
            "deadline": deadline,
        },
    }
    digest = agent_wallet_digest(
        agent_id=ref.agent_id,
        new_wallet=wallet,
        owner=owner,
        deadline=deadline,
        chain_id=client.chain_id,
        verifying_contract=client.identity_registry,
        name=name,
        version=version,
    )

    return {
        "agent_id": ref.agent_id,
        "chain_id": ref.chain_id,
        "agent_ref": str(ref),
        # First, and named unambiguously: signing this with the owner's key is
        # the mistake this whole result exists to prevent.
        "signer": wallet,
        "signer_note": (
            f"{wallet} must sign this -- the wallet being bound, NOT the agent's "
            f"owner ({owner}). The owner sends the transaction afterwards; the "
            f"wallet's signature is how it consents to being named."
        ),
        "owner": owner,
        "new_wallet": wallet,
        "deadline": deadline,
        "chain_timestamp": now,
        "expires_in_seconds": deadline - now,
        "max_deadline_delay": MAX_DEADLINE_DELAY,
        "typed_data": typed_data,
        "digest": "0x" + digest.hex(),
        "warnings": warnings
        + [
            f"This deadline is measured in chain time and lasts at most "
            f"{MAX_DEADLINE_DELAY} seconds. Sign and submit promptly; a signature "
            f"prepared in advance will be rejected as expired."
        ],
    }


def recover_signer(typed_data: dict[str, Any], signature: str | bytes) -> HexStr | None:
    """Who signed, by ECDSA, or None when the signature is not a plain one.

    None is not a failure. The registry falls back to ERC-1271 when recovery
    does not produce `newWallet`, so a smart-contract wallet's signature is
    legitimately unrecoverable here -- only that contract can judge it.
    """
    try:
        from eth_account import Account
        from eth_account.messages import encode_typed_data

        raw = (
            signature
            if isinstance(signature, bytes)
            else Web3.to_bytes(hexstr=HexStr(signature))
        )
        signable = encode_typed_data(full_message=typed_data)
        return Account.recover_message(signable, signature=raw)
    except Exception:
        # Any failure here means "not a plain ECDSA signature over this data",
        # which is a legitimate state, not an error to propagate.
        return None
