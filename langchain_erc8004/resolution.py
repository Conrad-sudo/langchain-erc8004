"""
Resolving an agentURI into a registration file, and verifying it points back.

This is the part of the package that has to assume it is under attack. The URI
comes from the agent being evaluated, the file it points at is written by that
agent, and the result flows into another agent's context as text. Every step
below is written for a hostile input, not a cooperative one.

The four jobs, in order:

  1. **Fetch.** `data:` decodes locally, `ipfs://` goes through a gateway list,
     `https://` streams over the network. Some agents store raw JSON directly
     in tokenURI, and some store nothing at all -- both are handled without
     pretending they are locators.
  2. **Harden.** Hostnames are resolved and the resulting *IP* checked, size
     caps are enforced mid-stream and after decompression, redirects are
     followed by hand so every hop is re-checked, and the whole resolution
     runs against one wall-clock budget.
  3. **Verify the join.** The file must claim the agent that was actually
     queried. See verify_registration -- this is the security boundary.
  4. **Cache.** Keyed by the URI, so setAgentURI invalidates naturally.

Framework-agnostic: toolkit.py converts these errors into ToolException.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import socket
import time
import zlib
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote_to_bytes, urljoin, urlsplit

import requests

from .agents import format_registry_ref
from .client import ERC8004Error

# The `type` a spec-compliant registration file declares.
SPEC_TYPE = "https://eips.ethereum.org/EIPS/eip-8004#registration-v1"

# Outcomes of the join check. A bare boolean is not enough: on live chains most
# real agents fail strict verification, and they fail for reasons with very
# different security weight. "The file forgot to name its own id" and "this
# file describes somebody else's agent" must not collapse into one `false`, or
# the flag gets ignored within a day.
VERIFIED = "verified"
NO_URI = "no-uri"
NOT_RESOLVED = "not-resolved"
NOT_JSON_OBJECT = "not-json-object"
NO_REGISTRATIONS_FIELD = "no-registrations-field"
NO_ENTRY_FOR_THIS_CHAIN = "no-entry-for-this-chain"
CHAIN_OK_AGENTID_NULL = "chain-ok-agentid-null"
AGENTID_MISMATCH = "agentid-mismatch"

# How much of the returned document is worth quoting back. The description is
# attacker-written text heading for a model's context; the whole file is kept
# under `registration_file`, but the summary stays bounded.
MAX_SUMMARY_CHARS = 600


# ipaddress._BaseAddress is the documented base but does not declare the
# is_* classification properties, so the concrete union is what type checks.
IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

# Ranges Python's own is_* properties do not flag, verified against
# ipaddress on 3.12. RFC 6598 shared address space is deliberately excluded
# from is_private ("shared", not "private"), but it is carrier infrastructure
# reachable from inside many networks and a well-known SSRF filter bypass.
EXTRA_BLOCKED_NETWORKS = (
    ipaddress.ip_network("100.64.0.0/10"),  # RFC 6598 CGNAT
)


class ResolutionError(ERC8004Error):
    """A registration file could not be fetched, decoded or parsed."""


class UnsafeURIError(ResolutionError):
    """A URI pointed somewhere this package refuses to send a request."""


@dataclass(frozen=True)
class ResolutionConfig:
    """How, and whether, agentURIs get resolved.

    Defaults are deliberately conservative: network fetching is the one thing
    this package does that reaches outside the RPC endpoint, and it does so at
    an address chosen by the party being evaluated.
    """

    # Network fetching is opt-out in one flag, for sandboxes with no egress and
    # for callers who would rather not make outbound requests to an
    # attacker-chosen host at all. data: URIs still resolve -- they are local.
    enabled: bool = True
    ipfs_gateways: tuple[str, ...] = (
        "https://ipfs.io/ipfs/",
        "https://dweb.link/ipfs/",
    )
    # 5s, not 10: gateways are tried in series, so the timeout multiplies.
    # Measured against a dead gateway pair, 10s each meant a 23s stall inside
    # an agent loop before any answer came back. An endpoint that has sent
    # nothing in 5s is rarely about to.
    http_timeout: float = 5.0
    max_file_bytes: int = 1_000_000
    # Plain http:// is off by default: the file drives trust decisions, and on
    # http anyone on the path can rewrite it.
    allow_http: bool = False
    follow_redirects: int = 3
    # Turn on only for a local or private-network registry you control.
    allow_private_hosts: bool = False
    # One budget for the whole resolution, so a slow gateway cannot stall an
    # agent loop even while each individual request stays under its timeout.
    total_budget: float = 30.0
    cache_ttl: int = 300
    # Failures are cached far more briefly than successes: long enough that a
    # dead gateway is not re-dialled on every call in a loop, short enough that
    # a transient outage is not pinned for the full TTL.
    failure_cache_ttl: int = 30


@dataclass
class ResolvedFile:
    """The outcome of resolving one agentURI."""

    uri: str
    source: str | None = None  # what was actually fetched, after gateway rewrite
    document: Any = None
    error: str | None = None
    bytes_read: int = 0
    from_cache: bool = False
    # True/False when the CID could be checked against the bytes, None when
    # the CID's form puts it out of reach. Not applicable to data:/inline/https.
    content_verified: bool | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.document is not None


# ---- scheme dispatch ----


def resolve_uri(uri: str, cfg: ResolutionConfig) -> ResolvedFile:
    """Fetch and parse one agentURI. Never raises for a bad file -- reports it.

    Callers are asking "what does this agent claim", and an unreachable or
    malformed file is an answer to that question, not an exception to it. Only
    a programming error escapes.
    """
    if not uri:
        return ResolvedFile(uri=uri, error="the agent has no agentURI")

    started = time.monotonic()
    scheme = _scheme_of(uri)

    try:
        if scheme == "data":
            document, size = _decode_data_uri(uri, cfg)
            return ResolvedFile(uri=uri, source="data:", document=document, bytes_read=size)

        if scheme is None:
            # Some agents store the JSON document itself in tokenURI rather
            # than a locator. It is already the file; nothing to fetch.
            document = _parse_json(uri.encode("utf-8"), cfg)
            return ResolvedFile(
                uri=uri, source="inline", document=document, bytes_read=len(uri)
            )

        if scheme == "ipfs":
            return _fetch_ipfs(uri, cfg, started)

        if scheme in ("https", "http"):
            if scheme == "http" and not cfg.allow_http:
                raise UnsafeURIError(
                    "Refusing to fetch a registration file over plain http, where "
                    "anyone on the network path can rewrite it. Set allow_http=True "
                    "only if you understand that this file drives trust decisions."
                )
            if not cfg.enabled:
                raise ResolutionError(_disabled_message(uri))
            body, size, source = _http_get(uri, cfg, started)
            return ResolvedFile(
                uri=uri, source=source, document=_parse_json(body, cfg), bytes_read=size
            )

        raise ResolutionError(
            f"Unsupported agentURI scheme {scheme!r}. This package resolves "
            f"data:, ipfs:// and https:// (and http:// if explicitly enabled)."
        )
    except ResolutionError as err:
        return ResolvedFile(uri=uri, error=str(err))


def _disabled_message(uri: str) -> str:
    return (
        f"Resolution is disabled (resolve_uris=False), so {uri[:80]!r} was not "
        f"fetched. data: URIs and inline JSON still resolve, because they need "
        f"no network access."
    )


def _scheme_of(uri: str) -> str | None:
    """RFC 3986 scheme, or None when the value is not a locator at all."""
    from .registries.identity import uri_scheme

    return uri_scheme(uri)


# ---- data: URIs ----


def _decode_data_uri(uri: str, cfg: ResolutionConfig) -> tuple[Any, int]:
    """Decode `data:[<mediatype>][;base64][;enc=gzip],<payload>`.

    The `enc=gzip` variant is not in the ERC's own examples but is live on BSC
    today (`data:application/json;enc=gzip;level=6;base64,H4sI...`), where it
    is roughly 40% of that chain's data URIs. A decoder that assumes
    base64-then-JSON throws UnicodeDecodeError on every one of them.
    """
    header, separator, payload = uri[len("data:") :].partition(",")
    if not separator:
        raise ResolutionError("Malformed data: URI -- it has no ',' separating the payload.")

    params = [part.strip().lower() for part in header.split(";") if part.strip()]
    encoding = next(
        (part.split("=", 1)[1] for part in params if part.startswith("enc=")), None
    )

    # Live on Sepolia today: agents publishing
    # `data:application/json;base64,{"type"...` -- ;base64 declared, plain JSON
    # carried. Caught up front because it is unambiguous: `{` and `[` are not
    # in the base64 alphabet, so a payload starting with either cannot be
    # base64 whatever the header claims. Left to b64decode(validate=False) it
    # either raises "Incorrect padding" -- a symptom the reader can neither
    # recognise nor fix -- or silently discards every non-alphabet character
    # and decodes the remainder into bytes that were never a document.
    if "base64" in params and payload.lstrip()[:1] in ("{", "["):
        raise ResolutionError(
            "This data: URI declares ;base64 but its payload is plain JSON, so it "
            "cannot be decoded as declared. That is a bug in the agent's own "
            "registration URI rather than anything the reader can work around: the "
            "header is the only statement of how these bytes are encoded, and "
            "decoding past it would mean guessing at whatever an agent publishes. "
            "The agent's owner has to re-set the URI, either base64-encoding the "
            "payload or dropping ;base64 from the header."
        )

    try:
        raw = (
            base64.b64decode(payload, validate=False)
            if "base64" in params
            else (unquote_to_bytes(payload))
        )
    except (ValueError, TypeError) as err:
        raise ResolutionError(f"Could not base64-decode the data: URI: {err}") from err

    if len(raw) > cfg.max_file_bytes:
        raise ResolutionError(
            f"Registration file is {len(raw)} bytes, over the {cfg.max_file_bytes} byte limit."
        )

    # Trust the magic bytes over the declared encoding: an encoder that omits
    # `enc=gzip` still produces gzip, and gunzipping something that is already
    # JSON is not a risk -- JSON never starts with 0x1f 0x8b.
    if encoding in ("gzip", "x-gzip") or raw[:2] == b"\x1f\x8b":
        raw = _bounded_decompress(raw, cfg.max_file_bytes, wbits=31, label="gzip")
    elif encoding == "deflate":
        raw = _bounded_decompress(raw, cfg.max_file_bytes, wbits=15, label="deflate")

    return _parse_json(raw, cfg), len(raw)


def _bounded_decompress(raw: bytes, limit: int, *, wbits: int, label: str) -> bytes:
    """Decompress with a hard ceiling on the *output*.

    A few hundred compressed bytes can expand to gigabytes, so the size cap has
    to survive decompression -- checking only the compressed length would make
    the cap trivially bypassable by anyone who can set an agentURI.
    """
    try:
        decompressor = zlib.decompressobj(wbits)
        out = decompressor.decompress(raw, limit + 1)
    except zlib.error as err:
        raise ResolutionError(f"Could not {label}-decompress the payload: {err}") from err
    if len(out) > limit:
        raise ResolutionError(
            f"Registration file expands to more than {limit} bytes once "
            f"{label}-decompressed; refusing to buffer it."
        )
    return out


def _parse_json(raw: bytes, cfg: ResolutionConfig) -> Any:
    """Parse as JSON, and only as JSON. Never eval, never pickle."""
    if len(raw) > cfg.max_file_bytes:
        raise ResolutionError(
            f"Registration file is {len(raw)} bytes, over the {cfg.max_file_bytes} byte limit."
        )
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise ResolutionError(f"Registration file is not valid JSON: {err}") from err


# ---- CID verification ----

# Multicodec and multihash numbers we can check against content directly.
CODEC_RAW = 0x55
CODEC_DAG_PB = 0x70
HASH_SHA2_256 = 0x12

# What content_verified reports. `None` is a third state on purpose: "we did
# not check" must never be presentable as "we checked and it was fine".
UNVERIFIABLE = None


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    """One unsigned LEB128 varint. Returns (value, next_offset)."""
    value = shift = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
    raise ValueError("truncated varint")


def parse_cid(cid: str) -> dict[str, Any] | None:
    """Decode the parts of a CID we need, or None if we cannot read it.

    Only base32 CIDv1 is decoded. CIDv0 (`Qm...`) is base58btc and always
    dag-pb, which is unverifiable here anyway (see verify_cid), so it is
    identified rather than decoded.
    """
    if not cid:
        return None
    if cid.startswith("Qm"):
        return {"version": 0, "codec": CODEC_DAG_PB, "hash_code": HASH_SHA2_256}
    if cid[0] not in ("b", "B"):
        return None  # some other multibase; not worth a decoder
    body = cid[1:]
    try:
        raw = base64.b32decode(body.upper() + "=" * (-len(body) % 8))
        version, offset = _read_varint(raw, 0)
        codec, offset = _read_varint(raw, offset)
        hash_code, offset = _read_varint(raw, offset)
        length, offset = _read_varint(raw, offset)
    except (ValueError, TypeError):
        return None
    digest = raw[offset : offset + length]
    if version != 1 or len(digest) != length:
        return None
    return {"version": 1, "codec": codec, "hash_code": hash_code, "digest": digest}


def verify_cid(cid: str, content: bytes) -> bool | None:
    """Whether `content` is genuinely what `cid` names.

    This is the check that makes gateway retrieval trustless: a CID is a hash
    of the content, so a gateway that returns different bytes can be caught
    without trusting it. Without this, any gateway -- or anyone who can
    intercept one -- can substitute a registration file at will.

    Returns True (matches), False (does not match -- the gateway is lying), or
    None when the CID's shape puts it out of reach:

      * CIDv0 `Qm...` and CIDv1 dag-pb wrap content in a UnixFS protobuf and
        chunk large files into a merkle DAG, so the digest covers a node, not
        the bytes. Verifying those means reimplementing UnixFS.
      * Anything not sha2-256.

    CIDv1 + raw + sha2-256 (`bafkrei...`) is the modern single-block form and
    verifies with nothing but hashlib.
    """
    parsed = parse_cid(cid)
    if parsed is None:
        return UNVERIFIABLE
    if parsed["version"] != 1 or parsed["codec"] != CODEC_RAW:
        return UNVERIFIABLE
    if parsed["hash_code"] != HASH_SHA2_256:
        return UNVERIFIABLE
    return hashlib.sha256(content).digest() == parsed["digest"]


# ---- ipfs:// ----


def _ipfs_path(uri: str) -> str:
    """`ipfs://{cid}[/path]` -> `{cid}[/path]`, tolerating an `ipfs/` prefix."""
    remainder = uri[len("ipfs://") :].lstrip("/")
    if remainder.startswith("ipfs/"):
        remainder = remainder[len("ipfs/") :]
    if not remainder:
        raise ResolutionError(f"Malformed ipfs URI {uri!r}: no CID.")
    return remainder


def _fetch_ipfs(uri: str, cfg: ResolutionConfig, started: float) -> ResolvedFile:
    """Try each configured gateway in turn; report every failure if all fail."""
    if not cfg.enabled:
        raise ResolutionError(_disabled_message(uri))
    if not cfg.ipfs_gateways:
        raise ResolutionError("No IPFS gateways are configured, so ipfs:// cannot resolve.")

    path = _ipfs_path(uri)
    # Only the CID names the content; a trailing path selects a file inside a
    # directory, whose bytes the root CID does not directly hash.
    cid = path.split("/")[0]
    verifiable = "/" not in path

    failures = []
    for gateway in cfg.ipfs_gateways:
        url = gateway.rstrip("/") + "/" + path
        try:
            body, size, source = _http_get(url, cfg, started, label="Gateway")
            verified = verify_cid(cid, body) if verifiable else UNVERIFIABLE
            if verified is False:
                # The CID is a hash of the content, so this gateway returned
                # something other than what was asked for. Do not parse it, and
                # do not fall through to another gateway with it -- try the
                # next one instead, but never accept these bytes.
                failures.append(
                    f"{urlsplit(url).netloc}: content does not match the CID "
                    f"(the gateway returned different bytes)"
                )
                continue
            return ResolvedFile(
                uri=uri,
                source=source,
                document=_parse_json(body, cfg),
                bytes_read=size,
                content_verified=verified,
            )
        except ResolutionError as err:
            failures.append(f"{urlsplit(url).netloc}: {err}")
    raise ResolutionError(
        "Every IPFS gateway failed for " + uri + " -- " + "; ".join(failures)
    )


# ---- https:// ----


def _http_get(
    url: str, cfg: ResolutionConfig, started: float, *, label: str = "Server"
) -> tuple[bytes, int, str]:
    """GET with SSRF checks on every hop, a streamed size cap, and one budget.

    `label` names whoever answered, because this function serves two callers
    with different diagnoses. "Gateway returned HTTP 404" for an agent's own
    https:// registration file blames an intermediary that is not involved:
    the agent published a URL that 404s, and the reader's gateway list has
    nothing to do with it.
    """
    current = url
    for _ in range(cfg.follow_redirects + 1):
        _remaining_budget(cfg, started)  # raises when exhausted
        _assert_safe_url(current, cfg)
        try:
            response = requests.get(
                current,
                stream=True,
                timeout=(cfg.http_timeout, cfg.http_timeout),
                allow_redirects=False,  # followed by hand so each hop is re-checked
                headers={"Accept": "application/json"},
            )
        except requests.RequestException as err:
            raise ResolutionError(f"Request failed: {type(err).__name__}: {err}") from err

        with response:
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                if not location:
                    raise ResolutionError("Redirect response carried no Location header.")
                # Relative redirects are legal, so resolve against the current URL.
                current = urljoin(current, location)
                continue
            if response.status_code >= 400:
                raise ResolutionError(
                    f"{label} returned HTTP {response.status_code} for "
                    f"{urlsplit(current).netloc}."
                )
            body = _read_capped(response, cfg, started)
            return body, len(body), current

    raise ResolutionError(
        f"More than {cfg.follow_redirects} redirects while resolving {url!r}."
    )


def _read_capped(response: requests.Response, cfg: ResolutionConfig, started: float) -> bytes:
    """Read the body, enforcing the cap *during* the stream.

    Checking Content-Length is not enough -- it is attacker-supplied and may be
    absent. A 10 GB response must not be buffered before anyone notices, so the
    limit is applied chunk by chunk and the budget re-checked as it goes.
    """
    chunks = bytearray()
    for chunk in response.iter_content(chunk_size=8192):
        _remaining_budget(cfg, started)
        chunks.extend(chunk)
        if len(chunks) > cfg.max_file_bytes:
            raise ResolutionError(
                f"Registration file exceeds the {cfg.max_file_bytes} byte limit; "
                f"stopped reading."
            )
    return bytes(chunks)


def _remaining_budget(cfg: ResolutionConfig, started: float) -> float:
    elapsed = time.monotonic() - started
    if elapsed >= cfg.total_budget:
        raise ResolutionError(
            f"Resolution exceeded its {cfg.total_budget}s budget. One slow endpoint "
            f"must not stall the caller indefinitely."
        )
    return cfg.total_budget - elapsed


# ---- SSRF ----


def _assert_safe_url(url: str, cfg: ResolutionConfig) -> None:
    """Refuse to send a request anywhere that is not a public internet address.

    The hostname is resolved and the resulting *IPs* are checked. String
    matching is not enough: `http://localhost`, `http://127.0.0.1`,
    `http://[::1]`, `http://2130706433`, and a hostname whose A record simply
    points at 169.254.169.254 all reach the same places, and only the last
    step of DNS resolution reveals it.

    Known residual risk: a name that resolves to a public IP here and a private
    one when requests connects (DNS rebinding) would slip past. Closing that
    needs connection-level pinning; `allow_private_hosts` stays the switch for
    anyone deliberately targeting a private registry.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURIError(f"Refusing to fetch non-HTTP URL {url[:80]!r}.")
    if parts.scheme == "http" and not cfg.allow_http:
        raise UnsafeURIError(
            f"Refusing to follow a redirect to plain http ({urlsplit(url).netloc})."
        )
    host = parts.hostname
    if not host:
        raise UnsafeURIError(f"URL has no host: {url[:80]!r}")
    if cfg.allow_private_hosts:
        return

    for address in _resolve_all(host):
        if not _is_public(address):
            raise UnsafeURIError(
                f"Refusing to fetch {host} -- it resolves to {address}, which is a "
                f"private, loopback, link-local or otherwise reserved address. A "
                f"registration file is fetched from an address the agent chooses, "
                f"so this would let it aim requests at your internal network. Set "
                f"allow_private_hosts=True only for a registry you control."
            )


def _resolve_all(host: str) -> list[IPAddress]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as err:
        raise UnsafeURIError(f"Could not resolve host {host!r}: {err}") from err

    addresses: list[IPAddress] = []
    for info in infos:
        try:
            address = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        # ::ffff:127.0.0.1 is loopback wearing an IPv6 costume; is_loopback on
        # the v6 form returns False, so unwrap before judging it.
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        addresses.append(address)
    if not addresses:
        raise UnsafeURIError(f"Host {host!r} resolved to no usable address.")
    return addresses


def _is_public(address: IPAddress) -> bool:
    if any(address in network for network in EXTRA_BLOCKED_NETWORKS):
        return False
    return not (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
        or address.is_unspecified
    )


# ---- the join (§7.4) ----


@dataclass
class Verification:
    """Whether a registration file claims the agent it was fetched for."""

    verified: bool
    reason: str
    warnings: list[str] = field(default_factory=list)
    matched_entry: dict | None = None


def verify_registration(
    document: Any, *, chain_id: int, identity_registry: str, agent_id: int
) -> Verification:
    """The security boundary: does this file claim the agent we queried?

    `registrations[]` is written by the agent itself and enforced by nobody, so
    it is a claim, not a fact. Nothing stops an agent pointing its agentURI at
    a well-regarded agent's file and inheriting its reputation -- unless the
    file names *this* registry and *this* agentId.

    Both halves must hold **on the same entry**. Checking them independently is
    a real vulnerability rather than a style choice: a file listing
    `{id: 1, registry: BSC}` and `{id: null, registry: Base}` satisfies "some
    entry matches my registry" and "some entry matches my id" while claiming
    nothing at all about Base agent 1. That file is live on Base today.
    """
    warnings: list[str] = []
    if not isinstance(document, dict):
        return Verification(False, NOT_JSON_OBJECT, ["The file is not a JSON object."])

    declared_type = document.get("type")
    if declared_type is None:
        warnings.append(
            "The file declares no `type`, so it may not be an ERC-8004 registration "
            "file at all."
        )
    elif not (isinstance(declared_type, str) and declared_type.endswith("registration-v1")):
        warnings.append(
            f"The file declares type {str(declared_type)[:80]!r}, not the "
            f"registration-v1 type this package expects."
        )

    entries = document.get("registrations")
    if not isinstance(entries, list):
        warnings.append(
            "The file has no `registrations` list, so it makes no claim about which "
            "agent it describes and cannot be tied to this one."
        )
        return Verification(False, NO_REGISTRATIONS_FIELD, warnings)

    expected = format_registry_ref(chain_id, identity_registry).lower()
    # Filter to this registry *first*, then look for our id inside that subset.
    mine = [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and str(entry.get("agentRegistry", "")).strip().lower() == expected
    ]

    if not mine:
        others = [
            str(e.get("agentRegistry"))
            for e in entries
            if isinstance(e, dict) and e.get("agentRegistry")
        ]
        warnings.append(
            f"The file lists no registration on this chain and registry "
            f"({expected}). It names {others[:3] if others else 'nothing'}. This is "
            f"the file of a different agent, or a template that was never filled in."
        )
        return Verification(False, NO_ENTRY_FOR_THIS_CHAIN, warnings)

    for entry in mine:
        if _same_id(entry.get("agentId"), agent_id):
            return Verification(True, VERIFIED, warnings, matched_entry=entry)

    claimed = [entry.get("agentId") for entry in mine]
    if all(value is None for value in claimed):
        warnings.append(
            "The file names this registry but leaves its agentId null, so it never "
            "actually claims to be this agent. Common in templates written before "
            "the id was known -- weaker than a mismatch, but not proof of anything."
        )
        return Verification(False, CHAIN_OK_AGENTID_NULL, warnings)

    warnings.append(
        f"The file claims agentId {claimed} on this registry, but it was fetched for "
        f"agent {agent_id}. Treat this as another agent's file: anything it says "
        f"about identity, endpoints or reputation belongs to {claimed}, not "
        f"{agent_id}."
    )
    return Verification(False, AGENTID_MISMATCH, warnings)


def _same_id(claimed: Any, agent_id: int) -> bool:
    """Numeric comparison, so "412" and 412 agree and "abc" does not throw."""
    if isinstance(claimed, bool) or claimed is None:
        return False
    if isinstance(claimed, int):
        return claimed == agent_id
    if isinstance(claimed, str) and claimed.strip().isdigit():
        return int(claimed) == agent_id
    return False


# ---- cache ----


class RegistrationCache:
    """TTL cache keyed by (chain_id, agent_id, uri).

    Keying on the URI means a setAgentURI naturally invalidates the entry: the
    new URI simply misses.

    Failures are cached too, but briefly. Not caching them at all sounds
    safer and is not: a dead IPFS gateway then costs the full timeout on every
    single call, so a loop asking about one agent repeatedly pays it again and
    again. A short negative TTL absorbs that without pinning a transient outage
    for the success TTL.
    """

    def __init__(self, ttl: int = 300, failure_ttl: int = 30) -> None:
        self.ttl = ttl
        self.failure_ttl = failure_ttl
        self._entries: dict[tuple[int, int, str], tuple[float, float, ResolvedFile]] = {}

    def get(self, key: tuple[int, int, str]) -> ResolvedFile | None:
        found = self._entries.get(key)
        if found is None:
            return None
        stored_at, ttl, value = found
        if time.monotonic() - stored_at > ttl:
            del self._entries[key]
            return None
        return value

    def put(self, key: tuple[int, int, str], value: ResolvedFile) -> None:
        ttl = self.ttl if value.ok else self.failure_ttl
        self._entries[key] = (time.monotonic(), ttl, value)

    def clear(self) -> None:
        self._entries.clear()


# ---- optional endpoint domain check (§7.5) ----

WELL_KNOWN_PATH = "/.well-known/agent-registration.json"


def well_known_url(endpoint: str) -> str:
    """The `.well-known` registration URL for an endpoint's domain."""
    parts = urlsplit(endpoint if "://" in endpoint else f"https://{endpoint}")
    if not parts.netloc:
        raise ResolutionError(f"Could not read a domain out of endpoint {endpoint[:80]!r}.")
    return f"https://{parts.netloc}{WELL_KNOWN_PATH}"


def same_domain(left: str | None, right: str | None) -> bool:
    """Whether two URLs share a host, ignoring scheme, port and path."""
    if not left or not right:
        return False
    a = urlsplit(left if "://" in left else f"https://{left}").hostname
    b = urlsplit(right if "://" in right else f"https://{right}").hostname
    return bool(a and b and a.lower() == b.lower())
