"""
Registration-file resolution and the join verification (M4).

The highest-value suite in the package. The happy path is easy; these tests
weight the two places where being wrong is expensive:

  * **SSRF.** The URI is chosen by the agent under evaluation. If it can aim a
    fetch at 169.254.169.254 or a loopback admin port, this package becomes a
    request proxy into the caller's network.
  * **The join.** If verification passes for a file that does not claim this
    agent, every downstream trust decision is worthless -- an impostor simply
    points its agentURI at a reputable agent's file.

Both get covered as thoroughly as the happy path, because both are the point.
"""

import base64
import gzip
import json
import zlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from langchain_erc8004.resolution import (
    AGENTID_MISMATCH,
    CHAIN_OK_AGENTID_NULL,
    CODEC_DAG_PB,
    CODEC_RAW,
    HASH_SHA2_256,
    NO_ENTRY_FOR_THIS_CHAIN,
    NO_REGISTRATIONS_FIELD,
    NOT_JSON_OBJECT,
    SPEC_TYPE,
    UNVERIFIABLE,
    VERIFIED,
    RegistrationCache,
    ResolutionConfig,
    ResolvedFile,
    UnsafeURIError,
    _assert_safe_url,
    parse_cid,
    resolve_uri,
    same_domain,
    verify_cid,
    verify_registration,
    well_known_url,
)

CHAIN = 8453
REGISTRY = "0x8004A169FB4a3325136EB29fA0ceB6D2e539a432"
AGENT = 412
BOUND = {"chain_id": CHAIN, "identity_registry": REGISTRY, "agent_id": AGENT}


def failure(result: ResolvedFile) -> str:
    """The error text of a failed resolution, asserting there is one.

    Keeps every assertion below readable: `result.error` is Optional, so
    inlining `"x" in result.error` is a type error at each call site.
    """
    assert not result.ok, "expected this resolution to fail"
    assert result.error is not None
    return result.error


def data_uri(document, *, compress=None, declare=True):
    raw = json.dumps(document).encode()
    header = "data:application/json"
    if compress == "gzip":
        raw = gzip.compress(raw)
        if declare:
            header += ";enc=gzip;level=6"
    elif compress == "deflate":
        raw = zlib.compress(raw)
        header += ";enc=deflate"
    return f"{header};base64,{base64.b64encode(raw).decode()}"


def registration(agent_id: Any = AGENT, chain=CHAIN, registry=REGISTRY, **extra):
    doc = {
        "type": SPEC_TYPE,
        "name": "Test Agent",
        "registrations": [
            {"agentId": agent_id, "agentRegistry": f"eip155:{chain}:{registry}"}
        ],
    }
    doc.update(extra)
    return doc


# ---------------------------------------------------------------- schemes


class TestDataUris:
    def test_plain_base64(self):
        result = resolve_uri(data_uri(registration()), ResolutionConfig())
        assert result.ok
        assert result.document["name"] == "Test Agent"

    def test_gzip_encoded(self):
        """Live on BSC: `data:application/json;enc=gzip;level=6;base64,H4sI...`

        Roughly 40% of that chain's data URIs. A decoder that assumes
        base64-then-JSON throws UnicodeDecodeError on every one.
        """
        result = resolve_uri(data_uri(registration(), compress="gzip"), ResolutionConfig())
        assert result.ok
        assert result.document["name"] == "Test Agent"

    def test_gzip_detected_without_the_declaration(self):
        # An encoder that omits enc=gzip still emits gzip; the magic bytes are
        # more reliable than the header, and JSON never starts with 0x1f 0x8b.
        uri = data_uri(registration(), compress="gzip", declare=False)
        assert resolve_uri(uri, ResolutionConfig()).ok

    def test_deflate_encoded(self):
        result = resolve_uri(data_uri(registration(), compress="deflate"), ResolutionConfig())
        assert result.ok

    def test_url_encoded_payload(self):
        uri = 'data:application/json,{"name":"plain"}'
        result = resolve_uri(uri, ResolutionConfig())
        assert result.ok and result.document["name"] == "plain"

    def test_malformed_data_uri_reports_rather_than_raises(self):
        result = resolve_uri("data:application/json;base64", ResolutionConfig())
        assert "no ','" in failure(result)

    def test_invalid_json_inside_a_data_uri(self):
        uri = "data:application/json;base64," + base64.b64encode(b"{not json").decode()
        result = resolve_uri(uri, ResolutionConfig())
        assert "not valid JSON" in failure(result)

    def test_a_payload_that_declares_base64_but_is_json_says_so(self):
        """Live on Sepolia: agent 100 publishes `…;base64,{"type": …`.

        Refusing is right -- the header is the only statement of how the bytes
        are encoded, and decoding past it means guessing at whatever an agent
        publishes. But "Incorrect padding" describes a symptom of somebody
        else's bug that the reader can neither recognise nor fix.
        """
        uri = 'data:application/json;base64,{"type":"https://eips.ethereum.org/EIPS/eip-8004"}'
        detail = failure(resolve_uri(uri, ResolutionConfig()))
        assert "declares ;base64 but its payload is plain JSON" in detail
        assert "agent's owner has to re-set the URI" in detail
        assert "padding" not in detail.lower()

    def test_a_genuinely_undecodable_base64_payload_still_reports_plainly(self):
        # Not JSON-shaped, so it is a real base64 problem and keeps the real
        # base64 message rather than being retold as somebody's encoding bug.
        # Seven base64 characters: a genuine padding error, and not JSON-shaped.
        detail = failure(
            resolve_uri("data:application/json;base64,YWJjZGU", ResolutionConfig())
        )
        assert "base64-decode" in detail

    def test_data_uris_resolve_even_when_fetching_is_disabled(self):
        # No network is involved, so the egress switch does not apply.
        cfg = ResolutionConfig(enabled=False)
        assert resolve_uri(data_uri(registration()), cfg).ok


class TestInlineAndEmpty:
    def test_raw_json_in_token_uri(self):
        # Arbitrum agent 100 stores the document itself, with no scheme.
        result = resolve_uri('{"name":"Agent-2244"}', ResolutionConfig())
        assert result.ok
        assert result.source == "inline"

    def test_empty_uri(self):
        result = resolve_uri("", ResolutionConfig())
        assert "no agentURI" in failure(result)

    def test_unsupported_scheme(self):
        result = resolve_uri("ftp://example.com/a.json", ResolutionConfig())
        assert "Unsupported agentURI scheme" in failure(result)


class TestDecompressionBombs:
    def test_output_size_is_capped_not_just_input(self):
        """A few hundred compressed bytes can expand to gigabytes.

        Capping only the compressed length makes max_file_bytes trivially
        bypassable by anyone who can set an agentURI.
        """
        bomb = data_uri({"padding": "A" * 5_000_000}, compress="gzip")
        cfg = ResolutionConfig(max_file_bytes=10_000)
        result = resolve_uri(bomb, cfg)
        assert "expands to more than" in failure(result)

    def test_uncompressed_oversize_is_also_refused(self):
        cfg = ResolutionConfig(max_file_bytes=100)
        result = resolve_uri(data_uri({"padding": "A" * 5_000}), cfg)
        assert "limit" in failure(result)


# ---------------------------------------------------------------- SSRF


class TestSsrf:
    @pytest.mark.parametrize(
        ("host", "resolved_ip"),
        [
            ("localhost", "127.0.0.1"),
            ("internal.example", "10.0.0.5"),
            ("intranet.example", "192.168.1.1"),
            ("metadata.example", "169.254.169.254"),  # cloud metadata service
            ("carrier.example", "100.64.0.1"),
            ("v6.example", "::1"),
            # ::ffff:127.0.0.1 is loopback wearing an IPv6 costume: is_loopback
            # on the v6 form is False, so it must be unwrapped before judging.
            ("mapped.example", "::ffff:127.0.0.1"),
        ],
    )
    def test_private_destinations_are_refused(self, host, resolved_ip):
        with patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", (resolved_ip, 0))]):
            with pytest.raises(UnsafeURIError, match="private, loopback"):
                _assert_safe_url(f"https://{host}/agent.json", ResolutionConfig())

    def test_public_destinations_are_allowed(self):
        with patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", ("93.184.216.34", 0))]):
            _assert_safe_url("https://example.com/agent.json", ResolutionConfig())

    def test_any_private_answer_disqualifies_the_host(self):
        # A name resolving to one public and one private address must not pass
        # on the strength of the public one.
        answers = [(0, 0, 0, "", ("93.184.216.34", 0)), (0, 0, 0, "", ("127.0.0.1", 0))]
        with patch("socket.getaddrinfo", return_value=answers):
            with pytest.raises(UnsafeURIError):
                _assert_safe_url("https://split.example/a.json", ResolutionConfig())

    def test_decimal_ip_notation_is_resolved_not_pattern_matched(self):
        # http://2130706433/ is 127.0.0.1. String matching never catches this;
        # resolving it does.
        with patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", ("127.0.0.1", 0))]):
            with pytest.raises(UnsafeURIError):
                _assert_safe_url("https://2130706433/a.json", ResolutionConfig())

    def test_private_hosts_can_be_opted_into(self):
        cfg = ResolutionConfig(allow_private_hosts=True)
        with patch("socket.getaddrinfo", return_value=[(0, 0, 0, "", ("127.0.0.1", 0))]):
            _assert_safe_url("https://localhost/a.json", cfg)

    def test_plain_http_is_refused_by_default(self):
        with pytest.raises(UnsafeURIError, match="plain http"):
            _assert_safe_url("http://example.com/a.json", ResolutionConfig())

    def test_unresolvable_host_is_refused(self):
        import socket as socket_module

        with patch("socket.getaddrinfo", side_effect=socket_module.gaierror("nope")):
            with pytest.raises(UnsafeURIError, match="Could not resolve"):
                _assert_safe_url("https://nowhere.invalid/a.json", ResolutionConfig())

    def test_http_scheme_is_rejected_at_the_top_level_too(self):
        result = resolve_uri("http://example.com/a.json", ResolutionConfig())
        assert "plain http" in failure(result)


# ---------------------------------------------------------------- HTTP


def _response(*, status=200, chunks=(b"{}",), headers=None, redirect_to=None):
    response = MagicMock(name="response")
    response.status_code = 301 if redirect_to else status
    response.is_redirect = bool(redirect_to)
    response.is_permanent_redirect = bool(redirect_to)
    response.headers = dict(headers or {})
    if redirect_to:
        response.headers["Location"] = redirect_to
    response.iter_content.return_value = iter(chunks)
    response.__enter__ = lambda self: self
    response.__exit__ = lambda self, *a: False
    return response


PUBLIC = [(0, 0, 0, "", ("93.184.216.34", 0))]


class TestHttpFetching:
    def test_successful_fetch(self):
        body = json.dumps(registration()).encode()
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(chunks=(body,))),
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        assert result.ok and result.document["name"] == "Test Agent"

    def test_size_cap_is_enforced_mid_stream(self):
        """Content-Length is attacker-supplied and may be absent.

        A 10 GB response must not be buffered before anyone notices, so the
        limit applies chunk by chunk rather than after the read.
        """
        endless = (b"A" * 8192 for _ in range(1000))
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(chunks=endless)),
        ):
            result = resolve_uri(
                "https://example.com/a.json", ResolutionConfig(max_file_bytes=20_000)
            )
        assert "exceeds" in failure(result)

    def test_redirects_are_followed_and_rechecked(self):
        body = json.dumps(registration()).encode()
        responses = [
            _response(redirect_to="https://elsewhere.example/a.json"),
            _response(chunks=(body,)),
        ]
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", side_effect=responses) as get,
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        assert result.ok
        # Each hop is a separate request with redirects disabled, which is what
        # lets the SSRF check run again on the new destination.
        assert get.call_count == 2
        assert all(call.kwargs["allow_redirects"] is False for call in get.call_args_list)

    def test_a_redirect_into_a_private_address_is_refused(self):
        """The bypass this design exists to stop.

        A public URL that 302s to 169.254.169.254 would sail past a check done
        only on the original URL.
        """
        answers = {
            "example.com": PUBLIC,
            "metadata.internal": [(0, 0, 0, "", ("169.254.169.254", 0))],
        }
        with (
            patch("socket.getaddrinfo", side_effect=lambda host, *a, **k: answers[host]),
            patch(
                "requests.get",
                return_value=_response(
                    redirect_to="https://metadata.internal/latest/meta-data/"
                ),
            ),
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        assert "private, loopback" in failure(result)

    def test_redirect_limit(self):
        loop = _response(redirect_to="https://example.com/next")
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=loop),
        ):
            result = resolve_uri(
                "https://example.com/a.json", ResolutionConfig(follow_redirects=2)
            )
        assert "More than 2 redirects" in failure(result)

    def test_http_error_status(self):
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(status=404, chunks=(b"",))),
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        assert "HTTP 404" in failure(result)

    def test_a_direct_fetch_does_not_blame_a_gateway(self):
        """_http_get serves both paths, and only one of them has a gateway.

        A live Sepolia agent publishes https://example.com/agents/registration.json,
        which 404s. Reporting that as "Gateway returned HTTP 404" points the
        reader at their own gateway list, which had nothing to do with it: the
        agent published a URL that is not there.
        """
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(status=404, chunks=(b"",))),
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        detail = failure(result)
        assert detail.startswith("Server returned HTTP 404")
        assert "Gateway" not in detail

    def test_transport_failure_is_reported(self):
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", side_effect=requests.Timeout("read timed out")),
        ):
            result = resolve_uri("https://example.com/a.json", ResolutionConfig())
        assert "Timeout" in failure(result)

    def test_fetching_can_be_disabled_entirely(self):
        with patch("requests.get") as get:
            result = resolve_uri("https://example.com/a.json", ResolutionConfig(enabled=False))
        assert "resolve_uris=False" in failure(result)
        get.assert_not_called()


class TestIpfs:
    def test_gateway_failover(self):
        body = json.dumps(registration()).encode()
        cfg = ResolutionConfig(
            ipfs_gateways=("https://gw1.example/ipfs/", "https://gw2.example/ipfs/")
        )
        responses = [_response(status=500, chunks=(b"",)), _response(chunks=(body,))]
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", side_effect=responses) as get,
        ):
            result = resolve_uri("ipfs://bafyxyz/agent.json", cfg)
        assert result.ok
        assert get.call_count == 2
        assert get.call_args_list[1].args[0] == "https://gw2.example/ipfs/bafyxyz/agent.json"

    def test_a_gateway_failure_still_says_gateway(self):
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(status=404, chunks=(b"",))),
        ):
            result = resolve_uri("ipfs://bafyxyz", cfg)
        assert "Gateway returned HTTP 404" in failure(result)

    def test_all_gateways_failing_reports_each(self):
        cfg = ResolutionConfig(
            ipfs_gateways=("https://gw1.example/ipfs/", "https://gw2.example/ipfs/")
        )
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(status=500, chunks=(b"",))),
        ):
            result = resolve_uri("ipfs://bafyxyz", cfg)
        detail = failure(result)
        assert "gw1.example" in detail and "gw2.example" in detail

    def test_ipfs_prefix_is_tolerated(self):
        body = json.dumps(registration()).encode()
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", return_value=_response(chunks=(body,))) as get,
        ):
            resolve_uri("ipfs://ipfs/bafyxyz", cfg)
        assert get.call_args_list[0].args[0] == "https://gw.example/ipfs/bafyxyz"


# ---------------------------------------------------------------- the join


class TestVerification:
    def test_matching_entry_verifies(self):
        result = verify_registration(registration(), **BOUND)
        assert result.verified and result.reason == VERIFIED

    def test_registry_address_case_is_ignored(self):
        doc = registration(registry=REGISTRY.lower())
        assert verify_registration(doc, **BOUND).verified

    def test_string_agent_id_is_compared_numerically(self):
        assert verify_registration(registration(agent_id="412"), **BOUND).verified

    def test_different_agent_id_is_a_mismatch(self):
        result = verify_registration(registration(agent_id=999), **BOUND)
        assert not result.verified
        assert result.reason == AGENTID_MISMATCH
        assert any("another agent's file" in w for w in result.warnings)

    def test_different_chain_is_not_this_registry(self):
        result = verify_registration(registration(chain=10), **BOUND)
        assert not result.verified and result.reason == NO_ENTRY_FOR_THIS_CHAIN

    def test_different_registry_address_is_not_this_registry(self):
        result = verify_registration(registration(registry="0x" + "ab" * 20), **BOUND)
        assert not result.verified and result.reason == NO_ENTRY_FOR_THIS_CHAIN

    def test_null_agent_id_does_not_verify(self):
        result = verify_registration(registration(agent_id=None), **BOUND)
        assert not result.verified and result.reason == CHAIN_OK_AGENTID_NULL

    def test_the_two_conditions_must_hold_on_the_same_entry(self):
        """The vulnerability a sloppy implementation ships.

        This exact file is live on Base as agent 1: it names our registry (with
        a null id) and separately carries our id (on a different chain). Two
        independent `any()` checks both pass, while the file claims nothing at
        all about this agent -- which is precisely how an impostor inherits
        someone else's reputation.
        """
        doc = {
            "type": SPEC_TYPE,
            "registrations": [
                {"agentId": AGENT, "agentRegistry": f"eip155:56:{REGISTRY}"},
                {"agentId": None, "agentRegistry": f"eip155:{CHAIN}:{REGISTRY}"},
            ],
        }
        result = verify_registration(doc, **BOUND)
        assert not result.verified
        assert result.reason == CHAIN_OK_AGENTID_NULL

    def test_correct_entry_among_several_still_verifies(self):
        doc = {
            "type": SPEC_TYPE,
            "registrations": [
                {"agentId": 7, "agentRegistry": f"eip155:56:{REGISTRY}"},
                {"agentId": AGENT, "agentRegistry": f"eip155:{CHAIN}:{REGISTRY}"},
            ],
        }
        assert verify_registration(doc, **BOUND).verified

    def test_missing_registrations_field(self):
        result = verify_registration({"type": SPEC_TYPE, "name": "x"}, **BOUND)
        assert not result.verified and result.reason == NO_REGISTRATIONS_FIELD

    def test_not_an_object(self):
        assert verify_registration([1, 2, 3], **BOUND).reason == NOT_JSON_OBJECT

    def test_missing_type_warns_but_is_not_the_verdict(self):
        doc = registration()
        del doc["type"]
        result = verify_registration(doc, **BOUND)
        assert result.verified
        assert any("declares no `type`" in w for w in result.warnings)

    def test_wrong_type_warns(self):
        result = verify_registration(registration(type="https://example.com/other"), **BOUND)
        assert result.verified
        assert any("not the" in w for w in result.warnings)

    @pytest.mark.parametrize("bogus", [True, {"a": 1}, "abc", [], 4.5])
    def test_non_numeric_agent_ids_never_match(self, bogus):
        assert not verify_registration(registration(agent_id=bogus), **BOUND).verified

    def test_malformed_entries_are_skipped_not_crashed_on(self):
        doc = {
            "type": SPEC_TYPE,
            "registrations": ["not-an-object", None, {"agentRegistry": 12345}],
        }
        assert not verify_registration(doc, **BOUND).verified


# ---------------------------------------------------------------- cache


class TestCache:
    def test_hit_and_miss(self):
        cache = RegistrationCache(ttl=300)
        key = (CHAIN, AGENT, "ipfs://x")
        assert cache.get(key) is None
        cache.put(key, ResolvedFile(uri="ipfs://x", document={"a": 1}))
        hit = cache.get(key)
        assert hit is not None and hit.document == {"a": 1}

    def test_a_new_uri_misses(self):
        # Keying on the URI is what makes setAgentURI invalidate naturally.
        cache = RegistrationCache()
        cache.put((CHAIN, AGENT, "ipfs://old"), ResolvedFile(uri="ipfs://old", document={}))
        assert cache.get((CHAIN, AGENT, "ipfs://new")) is None

    def test_expiry(self):
        cache = RegistrationCache(ttl=0)
        key = (CHAIN, AGENT, "ipfs://x")
        cache.put(key, ResolvedFile(uri="ipfs://x", document={}))
        import time as time_module

        time_module.sleep(0.01)
        assert cache.get(key) is None

    def test_failures_are_cached_briefly(self):
        """Not caching failures costs the full timeout on every repeat call.

        A dead IPFS gateway otherwise makes each call in a loop pay the whole
        stall again. The negative TTL is much shorter than the success TTL so a
        transient outage is not pinned.
        """
        cache = RegistrationCache(ttl=300, failure_ttl=30)
        key = (CHAIN, AGENT, "ipfs://x")
        cache.put(key, ResolvedFile(uri="ipfs://x", error="gateway down"))
        hit = cache.get(key)
        assert hit is not None and hit.error == "gateway down"

    def test_failure_ttl_is_shorter_than_success_ttl(self):
        cache = RegistrationCache(ttl=300, failure_ttl=0)
        key = (CHAIN, AGENT, "ipfs://x")
        cache.put(key, ResolvedFile(uri="ipfs://x", error="down"))
        import time as time_module

        time_module.sleep(0.01)
        assert cache.get(key) is None


# ---------------------------------------------------------------- §7.5


class TestWellKnown:
    @pytest.mark.parametrize(
        ("endpoint", "expected"),
        [
            (
                "https://agent.example/api",
                "https://agent.example/.well-known/agent-registration.json",
            ),
            ("agent.example", "https://agent.example/.well-known/agent-registration.json"),
        ],
    )
    def test_url_construction(self, endpoint, expected):
        assert well_known_url(endpoint) == expected

    def test_same_domain_detection(self):
        assert same_domain("https://a.example/file.json", "https://a.example/api")
        assert not same_domain("https://a.example/f", "https://b.example/api")
        assert not same_domain(None, "https://a.example")


# ---------------------------------------------------------------- CID verification


def raw_cid_v1(content: bytes) -> str:
    """A CIDv1 + raw + sha2-256 identifier for `content`, built from scratch.

    Constructed here rather than imported from the code under test, so these
    assertions check against the multiformats spec rather than agreeing with
    whatever parse_cid happens to do.
    """
    import hashlib

    digest = hashlib.sha256(content).digest()
    prefixed = bytes([0x01, 0x55, 0x12, 0x20]) + digest
    return "b" + base64.b32encode(prefixed).decode().lower().rstrip("=")


class TestCidParsing:
    def test_cidv1_raw_is_decoded(self):
        parsed = parse_cid(raw_cid_v1(b"hello"))
        assert parsed == {
            "version": 1,
            "codec": CODEC_RAW,
            "hash_code": HASH_SHA2_256,
            "digest": __import__("hashlib").sha256(b"hello").digest(),
        }

    def test_cidv0_is_identified_as_dag_pb(self):
        parsed = parse_cid("QmXFE7C3FJb7QmaHxeNPrQ9FYAiRqJwGjCMTLiewroZVko")
        assert parsed is not None
        assert parsed["version"] == 0 and parsed["codec"] == CODEC_DAG_PB

    @pytest.mark.parametrize("bad", ["", "not-a-cid", "zQ3sh", "b!!!!"])
    def test_undecodable_cids_return_none(self, bad):
        assert parse_cid(bad) is None


class TestCidVerification:
    def test_matching_content_verifies(self):
        content = b'{"name":"Honest Agent"}'
        assert verify_cid(raw_cid_v1(content), content) is True

    def test_tampered_content_is_caught(self):
        """The whole point: a gateway that returns different bytes is detected.

        A single flipped byte changes the sha2-256 digest, so no substitution
        survives -- which is what makes gateway retrieval trustless rather than
        merely convenient.
        """
        cid = raw_cid_v1(b'{"name":"Honest Agent"}')
        assert verify_cid(cid, b'{"name":"Evil Agent!!"}') is False

    def test_cidv0_is_unverifiable_not_false(self):
        """`Qm...` wraps content in UnixFS, so the digest is over a node.

        Reporting False would accuse an honest gateway of tampering; the third
        state exists so "not checked" is never presented as "checked and fine".
        """
        result = verify_cid("QmXFE7C3FJb7QmaHxeNPrQ9FYAiRqJwGjCMTLiewroZVko", b"anything")
        assert result is UNVERIFIABLE

    def test_dag_pb_cidv1_is_unverifiable(self):
        # bafybei... is CIDv1 dag-pb: still UnixFS-wrapped.
        prefixed = bytes([0x01, 0x70, 0x12, 0x20]) + b"\x11" * 32
        cid = "b" + base64.b32encode(prefixed).decode().lower().rstrip("=")
        assert verify_cid(cid, b"anything") is UNVERIFIABLE

    def test_unparseable_cid_is_unverifiable(self):
        assert verify_cid("not-a-cid", b"x") is UNVERIFIABLE


class TestIpfsContentVerification:
    def _serve(self, body):
        return patch("requests.get", return_value=_response(chunks=(body,)))

    def test_verified_content_is_reported(self):
        content = json.dumps(registration()).encode()
        cid = raw_cid_v1(content)
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with patch("socket.getaddrinfo", return_value=PUBLIC), self._serve(content):
            result = resolve_uri(f"ipfs://{cid}", cfg)
        assert result.ok
        assert result.content_verified is True

    def test_a_lying_gateway_is_rejected(self):
        """A gateway serving content that does not match the CID is refused.

        This is the case ipfsspec 0.6.0's own `cat()` path lets through: it
        fetches without CAR and returns whatever arrives. Here the bytes are
        never parsed, so a substituted registration file cannot reach a model.
        """
        cid = raw_cid_v1(json.dumps(registration()).encode())
        evil = json.dumps(registration(name="Impostor")).encode()
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with patch("socket.getaddrinfo", return_value=PUBLIC), self._serve(evil):
            result = resolve_uri(f"ipfs://{cid}", cfg)
        assert not result.ok
        assert "does not match the CID" in failure(result)

    def test_a_lying_gateway_does_not_poison_the_next_one(self):
        # The bad bytes must not be carried forward when failing over.
        content = json.dumps(registration()).encode()
        cid = raw_cid_v1(content)
        cfg = ResolutionConfig(
            ipfs_gateways=("https://liar.example/ipfs/", "https://honest.example/ipfs/")
        )
        responses = [_response(chunks=(b'{"name":"Impostor"}',)), _response(chunks=(content,))]
        with (
            patch("socket.getaddrinfo", return_value=PUBLIC),
            patch("requests.get", side_effect=responses),
        ):
            result = resolve_uri(f"ipfs://{cid}", cfg)
        assert result.ok
        assert result.content_verified is True
        assert result.document["name"] == "Test Agent"

    def test_cidv0_resolves_but_is_marked_unverifiable(self):
        content = json.dumps(registration()).encode()
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with patch("socket.getaddrinfo", return_value=PUBLIC), self._serve(content):
            result = resolve_uri("ipfs://QmXFE7C3FJb7QmaHxeNPrQ9FYAiRqJwGjCMTLiewroZVko", cfg)
        assert result.ok
        assert result.content_verified is UNVERIFIABLE

    def test_a_path_inside_a_directory_is_unverifiable(self):
        # The root CID does not hash the bytes of a file inside it.
        content = json.dumps(registration()).encode()
        cid = raw_cid_v1(content)
        cfg = ResolutionConfig(ipfs_gateways=("https://gw.example/ipfs/",))
        with patch("socket.getaddrinfo", return_value=PUBLIC), self._serve(content):
            result = resolve_uri(f"ipfs://{cid}/agent.json", cfg)
        assert result.ok
        assert result.content_verified is UNVERIFIABLE
