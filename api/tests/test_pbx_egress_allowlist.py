"""VOZ-N0-43: operator PBX allowlist for the ARI/Vicidial endpoints (finding 96a9a47f2d7b)."""

import ipaddress
import re
import socket
from http import HTTPStatus

import aiohttp
import pytest
from aiohttp import web
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from api.services.security import egress_guard
from api.services.security.egress_clients import _NoRedirectConnect, _refuse_redirects
from api.services.security.egress_flag import PbxAllowEntry, never_allowed, parse_pbx_allowlist
from api.services.security.egress_guard import (
    PBX_NOT_ALLOWED_REFUSAL as NOT_ALLOWED,
    QUERY_OR_FRAGMENT_REFUSAL as QUERY_OR_FRAGMENT,
    PBX_ALLOWLIST_MALFORMED_REFUSAL as MALFORMED,
    EgressBlocked, EgressTarget, check_pbx_url, check_pbx_url_shape, guard_pbx_egress,
)
from api.services.security.response_limits import LIMITED_SESSION

pytestmark = pytest.mark.usefixtures("no_operator_allowlist")  # each test sets the list it needs


def test_parse_allowlist_examples():  # red: ImportError
    assert parse_pbx_allowlist(
        "10.20.0.0/16:8088 ,[fd12:3456::/64]:8089, 192.168.1.7, fd12:3456::7"
    ) == (
        PbxAllowEntry(network=ipaddress.ip_network("10.20.0.0/16"), port=8088),
        PbxAllowEntry(network=ipaddress.ip_network("fd12:3456::/64"), port=8089),
        PbxAllowEntry(network=ipaddress.ip_network("192.168.1.7/32"), port=None),
        PbxAllowEntry(network=ipaddress.ip_network("fd12:3456::7/128"), port=None),
    )


@pytest.mark.parametrize("raw", [None, "", " , ,"])
def test_parse_allowlist_empty(raw):
    assert parse_pbx_allowlist(raw) == ()


@pytest.mark.parametrize("entry", [
    "10.0.0.1/8", "10.0.0.0/33", "pbx.example.com:0", "pbx.example.com:65536", "pbx.example.com:abc",
    "10.0.0.0/8:", "[fd12::/64]8089", "pbx_example.com", "http://pbx.example.com", "*.example.com",
    "0.0.0.0/0", "169.254.169.254", "127.0.0.1", "224.0.0.1", "fe80::/10", "fd00::/8", "::ffff:10.0.0.1",
    "10.0.0.256", "pbx.123", "198.18.0.0/24", "198.18.1.7", "198.18.0.0/15", "64:ff9b::/96", "2002::/16", "2001::/32",
])
def test_parse_allowlist_refuses_malformed_or_unsafe(entry):
    with pytest.raises(ValueError) as e:
        parse_pbx_allowlist(f"10.1.0.0/16, {entry}")
    assert repr(entry) in str(e.value)


# Written out, not read from NEVER_ALLOWED: a parametrization over the tuple loses a case when an entry is dropped.
NEVER_ALLOWED_NETWORKS = [
    "0.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4", "255.255.255.255/32",
    "::/96", "::ffff:0:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32",
    "fe80::/10", "ff00::/8", "fd00:ec2::254/128", "198.18.0.0/24", "198.18.1.0/24",
    "100.100.100.200/32", "192.0.0.192/32",  # cloud metadata outside link-local (Alibaba Cloud, Oracle Cloud)
]


@pytest.mark.parametrize("network", NEVER_ALLOWED_NETWORKS)
def test_every_never_allowed_network_is_refused_as_an_entry_and_as_an_address(network):
    net = ipaddress.ip_network(network)
    entry = f"[{net}]" if net.version == 6 else str(net)  # entry grammar: IPv6 goes in brackets
    with pytest.raises(ValueError) as e:
        parse_pbx_allowlist(entry)
    assert repr(entry) in str(e.value)
    assert never_allowed(net.network_address)


def test_never_allowed_judges_an_ipv4_mapped_address_as_its_ipv4():
    assert never_allowed(ipaddress.ip_address("::ffff:169.254.169.254"))


def test_entry_matching():
    (net,) = parse_pbx_allowlist("10.20.0.0/16:8088")
    assert net.matches_address(ipaddress.ip_address("10.20.0.5"), 8088)
    assert not net.matches_address(ipaddress.ip_address("10.20.0.5"), 5038)
    assert not net.matches_address(ipaddress.ip_address("10.21.0.5"), 8088)
    assert net.matches_address(ipaddress.ip_address("::ffff:10.20.0.5"), 8088)


def test_cell_network_constants_match_the_overlay():  # red: ImportError, then KeyError until the overlay pins them
    from api.services.security.egress_flag import CELL_APP_NETWORK, CELL_TURN_NETWORK
    from api.tests.support.cell_overlay import overlay_source

    networks = overlay_source()["networks"]
    subnet = lambda name: ipaddress.ip_network(networks[name]["ipam"]["config"][0]["subnet"])
    assert (subnet("app-network"), subnet("turn-net")) == (CELL_APP_NETWORK, CELL_TURN_NETWORK)


ROOT = re.compile(r"/?")
PUBLIC_IP = "93.184.216.34"  # what conftest's public_dns answers
# Assert on EgressBlocked.reason, never on str(e): the message carries the hint, and _PBX_HINT names every keyword.


def _dns(monkeypatch, *addresses, calls=None):
    def answer(*a, **k):
        if calls is not None:
            calls.append(a[0])
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, 1, 6, "", (ip, 0)) for ip in addresses]
    monkeypatch.setattr("socket.getaddrinfo", answer)


def _check(url):
    return check_pbx_url(url, field="ari_endpoint", path=ROOT)


def _refusal(url):
    with pytest.raises(EgressBlocked) as e:
        _check(url)
    return e.value.reason


@pytest.mark.parametrize("cell", [True, False])
@pytest.mark.parametrize("url", ["http://pbx.example.com:8088?", "http://169.254.169.254/latest/meta-data/x?",
                                 "http://pbx.example.com:8088#x"])
def test_shape_refuses_query_and_fragment_in_every_mode(monkeypatch, cell, url):  # red: ImportError
    if cell:
        monkeypatch.setenv("URL_GUARD_ENFORCE", "true")
    else:
        monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    with pytest.raises(EgressBlocked) as e:
        check_pbx_url_shape(url, field="ari_endpoint", path=ROOT)
    assert e.value.reason == QUERY_OR_FRAGMENT


@pytest.mark.parametrize("url,reason", [
    ("http://u:p@pbx.example.com:8088", "the URL carries credentials (user:password@); set them in the configuration's own fields"),
    ("ftp://pbx.example.com", "scheme 'ftp' is not one of http, https"),
    ("http://pbx.example.com:8088/latest/meta-data", "the path '/latest/meta-data' is not the expected one"),
    ("http:///ari", "the URL has no host"),
])
def test_shape_refuses_credentials_scheme_path_and_no_host_in_a_cell(enforced, url, reason):
    with pytest.raises(EgressBlocked) as e:
        check_pbx_url_shape(url, field="ari_endpoint", path=ROOT)
    assert e.value.reason == reason


def test_guard_off_query_refusal_hint_does_not_point_at_the_allowlist(monkeypatch):  # red: names the allowlist
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)  # the allowlist is never read in this mode
    with pytest.raises(EgressBlocked) as e:
        check_pbx_url_shape("http://pbx.example.com:8088?x", field="ari_endpoint", path=ROOT)
    assert "URL_GUARD_PBX_ALLOWLIST" not in e.value.hint and "'?'" in e.value.hint


def test_shape_accepts_the_bare_endpoint_in_a_cell(enforced):  # regression
    for url in ("http://pbx.example.com:8088", "https://pbx.example.com/"):
        check_pbx_url_shape(url, field="ari_endpoint", path=ROOT)


def test_shape_outside_a_cell_keeps_credentials_and_paths(monkeypatch):  # regression: today's behaviour
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    check_pbx_url_shape("http://u:p@pbx.example.com:8088/x", field="ari_endpoint", path=ROOT)


def test_empty_allowlist_refuses_a_private_destination_in_a_cell(enforced):
    assert _refusal("http://10.20.0.5:8088") == NOT_ALLOWED


def test_listed_range_and_port_pass_and_pin(enforced, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    assert _check("http://10.20.0.5:8088") == EgressTarget("10.20.0.5", "10.20.0.5")
    assert _refusal("http://10.20.0.5:5038") == NOT_ALLOWED  # listed range, other port


def test_name_resolving_into_a_listed_range_pins_to_its_resolved_address(enforced, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    _dns(monkeypatch, "10.20.0.5")
    assert _check("http://pbx.internal:8088") == EgressTarget("pbx.internal", "10.20.0.5")
    assert _check("http://pbx.internal.:8088") == EgressTarget("pbx.internal", "10.20.0.5")  # trailing dot dropped
    assert _refusal("http://pbx.internal:5038") == NOT_ALLOWED  # listed range, other port


@pytest.mark.parametrize("address", ["169.254.169.254", "127.0.0.1", "fd00:ec2::254", "198.18.0.5"])
def test_name_resolving_to_metadata_loopback_or_the_cell_is_refused(enforced, monkeypatch, address):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16")
    _dns(monkeypatch, address)
    assert _refusal("http://pbx.internal:8088") == NOT_ALLOWED


def test_a_host_name_entry_is_malformed():  # red: parsed as a name entry
    with pytest.raises(ValueError) as e:
        parse_pbx_allowlist("pbx.customer.com")
    assert "'pbx.customer.com'" in str(e.value) and "host names are not accepted" in str(e.value)


def test_a_host_name_entry_never_opens_a_private_destination(enforced, monkeypatch):  # red: pinned to 10.0.3.7
    # Whoever controls the name's DNS (the tenant whose PBX it is) would choose the internal host and port.
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "pbx.customer.com")
    _dns(monkeypatch, "10.0.3.7")
    with pytest.raises(EgressBlocked):
        _check("http://pbx.customer.com:6379")


def test_internal_service_name_is_refused_even_if_listed(enforced, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "172.16.0.0/12")
    assert _refusal("http://redis:6379") == "the host is an internal service name"


def test_public_destination_passes_through_the_current_guard(enforced, public_dns):  # regression
    assert _check("https://pbx.example.com:8089") == EgressTarget("pbx.example.com", PUBLIC_IP)


def test_one_unlisted_private_address_among_public_ones_blocks(enforced, monkeypatch):
    _dns(monkeypatch, PUBLIC_IP, "10.9.9.9")
    assert _refusal("https://pbx.example.com") == NOT_ALLOWED


def test_malformed_allowlist_fails_closed_at_check(enforced, public_dns, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.0.0.1/8")
    errors = []
    monkeypatch.setattr(egress_guard.logger, "error", errors.append)
    assert _refusal("https://pbx.example.com") == MALFORMED  # even public; the entry is not shown to the tenant
    assert "'10.0.0.1/8'" in errors[0]  # the operator finds it in the log


def _kind(url):
    with pytest.raises(EgressBlocked) as e:
        _check(url)
    return e.value.kind


def test_a_name_that_does_not_resolve_is_refused_as_unresolved(enforced, monkeypatch):  # red: no kind
    def no_such_host(*a, **k):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr("socket.getaddrinfo", no_such_host)
    assert _kind("http://pbx.missing.example:8088") is egress_guard.RefusalKind.UNRESOLVED


def test_a_never_allowed_address_is_permanent_and_an_unlisted_private_one_waits_for_the_operator(
    enforced, monkeypatch
):  # red: no kind
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    kinds = egress_guard.RefusalKind
    assert _kind("http://169.254.169.254:8088") is kinds.PERMANENT  # no allowlist value opens it
    assert _kind("http://10.30.0.5:8088") is kinds.OPERATOR  # the operator can list it
    assert _kind("http://10.20.0.5:5038") is kinds.OPERATOR  # listed range, port not listed


@pytest.mark.parametrize("answer", [("10.30.0.5", "169.254.169.254"), ("169.254.169.254", "10.30.0.5")])
def test_one_never_allowed_address_makes_the_refusal_permanent_in_any_order(enforced, monkeypatch, answer):
    _dns(monkeypatch, *answer)  # red: no kind
    assert _kind("http://pbx.internal:8088") is egress_guard.RefusalKind.PERMANENT


def test_a_malformed_allowlist_waits_for_the_operator(enforced, public_dns, monkeypatch):  # red: no kind
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.0.0.1/8")
    assert _kind("https://pbx.example.com") is egress_guard.RefusalKind.OPERATOR


def test_pbx_check_reuses_the_resolution_cache(enforced, monkeypatch):
    monkeypatch.setenv("URL_GUARD_PBX_ALLOWLIST", "10.20.0.0/16:8088")
    calls = []
    _dns(monkeypatch, "10.20.0.5", calls=calls)
    _check("http://pbx.internal:8088")
    _check("http://pbx.internal:8088")
    assert calls == ["pbx.internal"]  # one lookup for two checks (part A's _service_resolutions)


async def test_guard_off_checks_shape_only_and_never_resolves(monkeypatch):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: pytest.fail("resolved with the guard off"))
    assert await guard_pbx_egress("http://10.20.0.5:8088", field="ari_endpoint", path=ROOT) == EgressTarget()


@pytest.fixture
def hosted_guard_off(monkeypatch):
    """A hosted deployment (DEPLOYMENT_MODE other than oss) with the guard off: tool URLs get the legacy check there."""
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "saas")


async def _guard_off_refusal(url):
    with pytest.raises(EgressBlocked) as e:
        await guard_pbx_egress(url, field="ari_endpoint", path=ROOT)
    assert e.value.enforced is False
    return e.value


@pytest.mark.parametrize("url", ["http://169.254.169.254", "http://10.20.0.5:8088"])
async def test_guard_off_in_hosted_mode_refuses_a_private_pbx_destination(hosted_guard_off, url):  # red: not refused
    refusal = await _guard_off_refusal(url)
    assert refusal.reason == "ari_endpoint must resolve to a public IP address in SaaS mode"
    assert refusal.kind is egress_guard.RefusalKind.OPERATOR  # the operator can enforce the guard and list it


async def test_guard_off_in_hosted_mode_an_unresolved_host_is_transient(hosted_guard_off, monkeypatch):  # red
    def no_such_host(*a, **k):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr("socket.getaddrinfo", no_such_host)
    refusal = await _guard_off_refusal("http://pbx.missing.example:8088")
    assert refusal.reason == "Could not resolve service URL hostname"
    assert refusal.kind is egress_guard.RefusalKind.UNRESOLVED


async def test_guard_off_in_hosted_mode_a_bad_scheme_is_permanent(hosted_guard_off):  # red: not refused
    refusal = await _guard_off_refusal("ftp://pbx.example.com")
    assert refusal.reason == "ari_endpoint must be an http, https, ws, or wss URL"
    assert refusal.kind is egress_guard.RefusalKind.PERMANENT


async def test_guard_off_in_hosted_mode_resolves_off_the_event_loop(hosted_guard_off, monkeypatch):  # red: no lookup
    loop_threads = []

    def answer(*a, **k):
        loop_threads.append(egress_guard._on_event_loop())
        return [(socket.AF_INET, 1, 6, "", (PUBLIC_IP, 0))]

    monkeypatch.setattr("socket.getaddrinfo", answer)
    assert await guard_pbx_egress("https://pbx.example.com", field="ari_endpoint", path=ROOT) == EgressTarget()
    assert loop_threads == [False]  # one lookup, in a worker thread


def test_aiohttp_session_guard_off_is_the_caller_session_refusing_redirects(monkeypatch):
    calls = []
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kw: calls.append(kw) or "session")
    assert EgressTarget().aiohttp_session(timeout=7) == "session"
    # no pinning, trust_env left to the caller
    assert calls == [{"timeout": 7, "middlewares": (_refuse_redirects,), **LIMITED_SESSION}]


@pytest.fixture
async def pbx_server():
    """A local HTTP server standing in for the PBX; the bounce routes answer 302 to the Location under test."""
    seen = []

    async def info(request):
        seen.append(request.headers["Host"])
        return web.json_response({"ok": True})

    def bounce(location):
        async def handler(request):
            raise web.HTTPFound(location.format(port=request.url.port, other=request.url.port + 1))
        return handler

    app = web.Application()
    app.router.add_get("/ari/asterisk/info", info)
    app.router.add_get("/to-ip", bounce("http://127.0.0.2:{port}/ari/asterisk/info"))
    app.router.add_get("/to-port", bounce("http://pbx.example.com:{other}/ari/asterisk/info"))
    app.router.add_get("/to-name", bounce("http://other.example.com:{port}/ari/asterisk/info"))
    app.router.add_get("/to-self", bounce("http://127.0.0.1:{port}/ari/asterisk/info"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    yield runner.addresses[0][1], seen  # web_runner.py:284 (wheel 3.14.3)
    await runner.cleanup()


async def test_aiohttp_session_connects_to_the_checked_address(pbx_server):
    port, seen = pbx_server
    async with EgressTarget("pbx.example.com", "127.0.0.1").aiohttp_session() as session:
        async with session.get(f"http://pbx.example.com:{port}/ari/asterisk/info") as response:
            assert response.status == 200
    assert seen == [f"pbx.example.com:{port}"]  # the name stays in Host; the socket went to the checked address


@pytest.mark.parametrize("route", ["/to-ip", "/to-port", "/to-name"])
async def test_pinned_session_follows_no_redirect(pbx_server, route):
    port, seen = pbx_server
    async with EgressTarget("pbx.example.com", "127.0.0.1").aiohttp_session() as session:
        with pytest.raises(aiohttp.ClientResponseError) as e:
            await session.get(f"http://pbx.example.com:{port}{route}")
    assert e.value.status == 302 and seen == []  # refused at the 302, nothing followed


async def test_guard_off_session_follows_no_redirect(pbx_server):  # red: followed to the bounce target
    port, seen = pbx_server
    async with EgressTarget().aiohttp_session() as session:
        with pytest.raises(aiohttp.ClientResponseError) as e:
            await session.get(f"http://127.0.0.1:{port}/to-self")
    assert e.value.status == 302 and seen == []  # refused at the 302, nothing followed


@pytest.mark.parametrize("pinned", [True, False])  # False, red: the guard-off connect follows the redirect
@pytest.mark.parametrize("location", ["/ari/events?x=1", "ws://other.example:{port}/ari/events"])
async def test_pinned_websocket_handshake_follows_no_redirect(location, pinned):
    # A live handshake: a websockets release that bypassed process_redirect would follow the same-origin redirect.
    from websockets.asyncio.server import serve

    requests = []

    def redirect(connection, request):
        requests.append(request.path)
        response = connection.respond(HTTPStatus.FOUND, "")
        response.headers["Location"] = location.format(port=port)
        return response

    async with serve(lambda ws: None, "127.0.0.1", 0, process_request=redirect) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        target, host = (EgressTarget("pbx.internal", "127.0.0.1"), "pbx.internal") if pinned else (
            EgressTarget(), "127.0.0.1")
        connect = target.websocket_connect(f"ws://{host}:{port}/ari/events", open_timeout=5)
        with pytest.raises(InvalidStatus) as e:
            async with connect:
                pass
    assert e.value.response.status_code == 302 and requests == ["/ari/events"]  # refused, nothing followed


def test_websocket_connect_guard_off_is_the_caller_connect_refusing_redirects(monkeypatch):
    calls = []
    monkeypatch.setattr(_NoRedirectConnect, "__init__", lambda self, uri, **kw: calls.append((uri, kw)))
    connect = EgressTarget().websocket_connect("ws://pbx.internal:8088/ari/events", ping_interval=30)
    assert type(connect) is _NoRedirectConnect  # no host=, no proxy=: the caller's arguments only
    assert calls == [("ws://pbx.internal:8088/ari/events", {"ping_interval": 30})]


def test_pinned_websocket_refuses_every_redirect():
    connect = EgressTarget("pbx.internal", "10.20.0.5").websocket_connect(
        "ws://pbx.internal:8088/ari/events", ping_interval=30)
    # websockets 15 (the pinned one) calls it connection_kwargs; later releases create_connection_kwargs
    kwargs = getattr(connect, "connection_kwargs", None) or connect.create_connection_kwargs
    assert kwargs["host"] == "10.20.0.5" and connect.proxy is None
    same_origin = InvalidStatus(Response(302, "Found", Headers({"Location": "/ari/events?x=1"})))
    assert connect.process_redirect(same_origin) is same_origin  # raised as is (asyncio/client.py:564-566)
