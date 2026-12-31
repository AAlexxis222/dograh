"""Egress URL guard (VOZ-AC-B5-91 layer 2): a request to a tenant-configured URL never reaches IMDS or the internal network.

Two entry points. ``guard_egress()`` (async, for tool URLs): it takes the mode decision (``URL_GUARD_ENFORCE``, egress_flag.py), resolves
the host off the event loop and returns an ``EgressTarget`` whose client is ready to use: pinned to the validated
address, redirects off, no env settings. Every refusal is an ``EgressBlocked``, in both modes. Callers only choose
the wording (field, hint) and map the refusal to their own result shape.
``check_service_url()`` is the synchronous entry point for the service URLs a tenant configures (model providers,
embeddings, STT/TTS); it also admits ws and wss. Its lookups go through a short-lived cache. On an event loop a cache
miss never looks up: it raises ``ServiceHostUnresolved``, and async callers build their services through
``await build_resolving_service_hosts(builder, ...)``, which resolves the host off the loop and runs the build again.
``check_pbx_url()`` / ``guard_pbx_egress()`` are the entry for the PBX endpoints a tenant sets (Asterisk ARI, VICIdial):
a private destination passes only when the operator lists it in URL_GUARD_PBX_ALLOWLIST, and the connection is pinned
to the address that was checked (``EgressTarget.aiohttp_session`` / ``websocket_connect``, no redirect followed).
The pinned clients themselves live in ``egress_clients`` and the limits on what a server answers in ``response_limits``;
``EgressTarget``, ``MAX_LISTING_BYTES``, ``ResponseBodyRefused`` and ``ResponseBodyTimeout`` are re-exported here.
"""

import asyncio
import ipaddress
import re
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse, urlsplit

import httpx
from loguru import logger

from api.services.security.egress_clients import EgressTarget, ip_literal
from api.services.security.egress_flag import (
    PBX_ALLOWLIST_FLAG,
    IPAddress,
    never_allowed,
    pbx_allowlist,
    url_guard_enforced,
)
from api.services.security.response_limits import (  # noqa: F401 (re-exported)
    MAX_LISTING_BYTES,
    ResponseBodyRefused,
    ResponseBodyTimeout,
)
from api.utils import url_security
from api.utils.url_security import validate_user_configured_service_url

# Compose service names (docker-compose.yaml): inside the Docker network they resolve to private addresses.
_INTERNAL_HOSTNAMES = frozenset(
    {"localhost", "postgres", "redis", "minio", "api", "call", "ui", "nginx", "coturn"}
)
# Global unicast IPv6. Everything outside it (IPv4-compatible ::/96, IPv4-translated ::ffff:0:0:0/96, NAT64
# 64:ff9b::/96, site-local fec0::/10, ULA, link-local, multicast) is refused whatever is_global says.
_GLOBAL_UNICAST_V6 = ipaddress.ip_network("2000::/3")
_DEFAULT_HINT = (
    "point it at a public http(s) endpoint: private, loopback, link-local and internal "
    "service addresses are not reachable"
)
_SERVICE_HINT = (
    "point it at a public http(s) or ws(s) endpoint: private, loopback, link-local and internal "
    "service addresses are not reachable"
)
_PBX_HINT = (
    "ask the operator to list this PBX's address or range in URL_GUARD_PBX_ALLOWLIST, or use a public address; "
    "the URL is scheme://host[:port] plus the expected path, with no credentials, '?' or '#'"
)
# With the guard off the allowlist is never read: only the shape can be fixed.
_PBX_GUARD_OFF_HINT = "remove the '?' or '#': the URL is scheme://host[:port] plus the expected path"
_INTERNAL_REFUSAL = "the host maps to a private, loopback, link-local or otherwise internal address"
_TOOL_SCHEMES = ("http", "https")
_SERVICE_SCHEMES = ("http", "https", "ws", "wss")
# How long a service host's DNS answer is reused, and how many hosts are kept.
_RESOLUTION_TTL_SECONDS = 60.0
# A failure is kept only long enough to cover the build that runs again after the lookup, so a resolver hiccup does
# not refuse a host for a full minute.
_FAILED_RESOLUTION_TTL_SECONDS = 5.0
_RESOLUTION_CACHE_SIZE = 256

# A failed lookup may be a resolver hiccup: the refusal says so instead of reading like a bad configuration.
_UNRESOLVED = (
    "the host name could not be resolved (DNS failure; retry if the host is correct)"
)
# The PBX refusals a caller or test may match on (EgressBlocked.reason).
QUERY_OR_FRAGMENT_REFUSAL = (
    "the URL contains '?' or '#', which would let it replace the path the platform appends"
)
PBX_NOT_ALLOWED_REFUSAL = (
    f"the host maps to a private or internal address that {PBX_ALLOWLIST_FLAG} does not allow"
)
# Tenant-facing: the operator's entries and the parser's message go to the log only.
PBX_ALLOWLIST_MALFORMED_REFUSAL = (
    f"the operator's {PBX_ALLOWLIST_FLAG} is malformed, so no PBX destination is allowed until the operator fixes it"
)

# What a lookup answered: the addresses, or None when the name could not be resolved.
Resolution = tuple[str, ...] | None


class RefusalKind(StrEnum):
    """What, other than the tenant changing the URL, could make the same URL pass. Set by the code that refuses."""

    # Nothing: the URL's shape, an internal service name, an address no allowlist value opens (NEVER_ALLOWED).
    PERMANENT = "permanent"
    # The operator: a private address URL_GUARD_PBX_ALLOWLIST does not list, or a malformed allowlist.
    OPERATOR = "operator"
    # DNS: the host name did not resolve.
    UNRESOLVED = "unresolved"


class EgressBlocked(ValueError):
    """A URL the guard refuses, in the VOZ-AC-B0-28 shape: stable code, what, where, reason, hint, and its ``kind``.

    With the guard off (``enforced`` False) it carries the legacy DEPLOYMENT_MODE check's refusal and its message
    is that check's text, unchanged, so the flag-off outcome of every caller stays what it was.
    """

    code = "tool_url_blocked"
    what = "outbound request blocked before it left the platform"

    def __init__(
        self,
        host: str,
        reason: str,
        *,
        field: str,
        hint: str,
        enforced: bool = True,
        kind: RefusalKind = RefusalKind.PERMANENT,
    ):
        self.where = f"{field} host '{host}'"
        self.reason = reason
        self.hint = hint
        self.enforced = enforced
        self.kind = kind
        super().__init__(
            f"code={self.code} what={self.what} where={self.where} reason={reason} hint={hint}"
            if enforced
            else reason
        )


# The name the tool callers (custom tools, transfer resolver, MCP, tool management) import; the same class.
ToolUrlBlocked = EgressBlocked


def _is_internal_address(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Anything that is not public unicast: private, loopback, link-local, 100.64.0.0/10, unspecified, multicast.

    An IPv4-mapped address (::ffff:a.b.c.d) is judged by the IPv4 it carries, explicitly: the stdlib's answer for
    it changed between versions (3.13 delegates is_global to the embedded IPv4). Other IPv6 must be global unicast
    (2000::/3) and is_global, which also refuses 6to4 and Teredo, the forms that embed an IPv4 inside 2000::/3.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip not in _GLOBAL_UNICAST_V6:
            return True
    return not ip.is_global or ip.is_multicast


def _resolve(ascii_host: str, port: int) -> Resolution:
    """Every address the name maps to, or None when it cannot be resolved. Blocking, so never on an event loop:
    the cache raises its miss first, so this catches any other path (a tool URL checked on the loop)."""
    if _on_event_loop():
        raise RuntimeError(
            "blocking DNS lookup on the event loop: run this check in a worker thread"
        )
    try:
        infos = socket.getaddrinfo(ascii_host, port, type=socket.SOCK_STREAM)
    # UnicodeError: a label the IDNA codec refuses (too long, empty) fails before any lookup.
    except (socket.gaierror, UnicodeError):
        return None
    return tuple(str(info[4][0]) for info in infos)


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


_Key = tuple[str, int]


class ServiceHostUnresolved(Exception):
    """A service URL check met, on an event loop, a host the cache has no answer for.

    Not a ValueError: no caller may read it as a refusal. ``build_resolving_service_hosts`` resolves the host off
    the loop and runs the build again.
    """

    def __init__(self, host: str, port: int):
        super().__init__(
            f"service host '{host}' port {port} is not resolved yet: build the service through "
            "build_resolving_service_hosts"
        )
        self.host = host
        self.port = port


class _ResolutionCache:
    """What DNS answered for a (host, port), reused for a short TTL, LRU-bounded, thread-safe.

    It stores answers, never verdicts: every address is judged again on each check, and an expired entry is looked
    up again. A failure is kept too, for a shorter TTL, so the build that runs again after the lookup refuses it
    without a second one. A miss on a thread with no running event loop resolves inline; a miss on an event loop
    (the synchronous service builders run there) raises ``ServiceHostUnresolved`` at once, with no lookup. The
    defaults are the service URL check's settings.
    """

    def __init__(
        self,
        *,
        ttl: float = _RESOLUTION_TTL_SECONDS,
        failure_ttl: float = _FAILED_RESOLUTION_TTL_SECONDS,
        size: int = _RESOLUTION_CACHE_SIZE,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._ttl = ttl
        self._failure_ttl = failure_ttl
        self._size = size
        self._clock = clock
        self._entries: OrderedDict[_Key, tuple[float, Resolution]] = OrderedDict()
        self._lock = threading.Lock()

    def resolve(self, ascii_host: str, port: int) -> Resolution:
        key = (ascii_host, port)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[0] > self._clock():
                self._entries.move_to_end(key)
                return entry[1]
        if _on_event_loop():
            raise ServiceHostUnresolved(ascii_host, port)
        # Outside the lock: lookups of different hosts run in parallel.
        resolution = _resolve(ascii_host, port)
        with self._lock:
            ttl = self._failure_ttl if resolution is None else self._ttl
            self._entries[key] = (self._clock() + ttl, resolution)
            self._entries.move_to_end(key)
            while len(self._entries) > self._size:
                self._entries.popitem(last=False)
        return resolution

    def clear(self) -> None:
        """Forget every answer."""
        with self._lock:
            self._entries.clear()


_service_resolutions = _ResolutionCache()


def reset_service_resolutions() -> None:
    """Forget every service host answer the check has cached (a test starts from an empty cache)."""
    _service_resolutions.clear()


def _parse_url(url: str | None, field: str, hint: str) -> httpx.URL:
    """The URL the way the request will parse it, its ASCII host readable; refuses one it cannot parse."""
    try:
        parsed = httpx.URL(url)
        parsed.raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeError):
        raise EgressBlocked(
            "(unparseable)", "the URL cannot be parsed", field=field, hint=hint
        ) from None
    return parsed


def _default_port(parsed: httpx.URL) -> int:
    """The port the request connects to: the URL's own, or its scheme's default."""
    return parsed.port or (443 if parsed.scheme in ("https", "wss") else 80)


def _url_addresses(
    url: str | None,
    field: str,
    hint: str,
    schemes: tuple[str, ...],
    resolve: Callable[[str, int], Resolution],
) -> tuple[str, tuple[str, ...]]:
    """Parse the URL the way the request will, and return its host with every address that host maps to."""

    def blocked(
        host: str, reason: str, kind: RefusalKind = RefusalKind.PERMANENT
    ) -> EgressBlocked:
        return EgressBlocked(host, reason, field=field, hint=hint, kind=kind)

    if not url:
        raise blocked("(none)", "the URL has no host")
    parsed = _parse_url(url, field, hint)
    try:
        # httpx decodes punycode when the host is read: an invalid A-label raises IDNAError (a UnicodeError) here.
        host = parsed.host.rstrip(".")  # httpx already lower-cases it
    except UnicodeError:
        raise blocked("(unparseable)", "the URL cannot be parsed") from None
    # The name the request will use (IDNA 2008, as httpx encodes it). getaddrinfo on the Unicode name would
    # encode IDNA 2003 and resolve another domain for deviation characters (sharp s).
    ascii_host = parsed.raw_host.decode("ascii").rstrip(".")
    if parsed.scheme not in schemes:
        raise blocked(
            host or "(none)",
            f"scheme '{parsed.scheme}' is not one of {', '.join(schemes)}",
        )
    if not host:
        raise blocked("(none)", "the URL has no host")
    if host in _INTERNAL_HOSTNAMES:
        raise blocked(host, "the host is an internal service name")
    if ip_literal(host):
        return host, (host,)
    addresses = resolve(ascii_host, _default_port(parsed))
    if addresses is None:
        raise blocked(host, _UNRESOLVED, RefusalKind.UNRESOLVED)
    return host, addresses


def _judge_addresses(
    host: str,
    addresses: tuple[str, ...],
    *,
    field: str,
    hint: str,
    allows: Callable[[IPAddress], bool] = lambda ip: False,
    operator_can_open: Callable[[IPAddress], bool] = lambda ip: False,
    refusal: str = _INTERNAL_REFUSAL,
) -> None:
    """Refuse the host unless every address it maps to is public or one ``allows`` accepts: one bad record blocks.

    The refusal is OPERATOR when the operator could open every refused address (``operator_can_open``), else
    PERMANENT: one address nothing can open decides it, whatever the order of the answer.
    """
    if not addresses:
        raise EgressBlocked(
            host,
            "the host name has no address",
            field=field,
            hint=hint,
            kind=RefusalKind.UNRESOLVED,
        )
    refused: dict[RefusalKind, str] = {}
    for address in addresses:
        ip = ip_literal(address)
        # unreadable is not vouched for
        if ip is None or (_is_internal_address(ip) and not allows(ip)):
            openable = ip is not None and operator_can_open(ip)
            refused.setdefault(RefusalKind.OPERATOR if openable else RefusalKind.PERMANENT, address)
    if refused:
        kind = RefusalKind.PERMANENT if RefusalKind.PERMANENT in refused else RefusalKind.OPERATOR
        logger.warning(f"Egress guard blocked '{host}': it maps to {refused[kind]}")
        raise EgressBlocked(host, refusal, field=field, hint=hint, kind=kind)


def _legacy_kind(url: str, error: ValueError) -> RefusalKind:
    """The kind of a refusal by the legacy DEPLOYMENT_MODE check, read from the error's cause and the URL, never its text."""
    if isinstance(error.__cause__, socket.gaierror):
        return RefusalKind.UNRESOLVED
    if isinstance(error, UnicodeError):  # an IDNA label the codec refuses
        return RefusalKind.PERMANENT
    try:
        parsed = urlparse(url)
        parsed.port  # noqa: B018 - raises on a bad port, as the check's own parse does
        readable = parsed.scheme in _SERVICE_SCHEMES and bool(parsed.hostname)
    except ValueError:
        readable = False
    # A readable URL was refused for its destination (localhost, private, loopback, link-local): the operator's mode
    # decides that, not the URL's shape.
    return RefusalKind.OPERATOR if readable else RefusalKind.PERMANENT


def _legacy_check(url: str | None, field: str, hint: str) -> None:
    """The pre-existing DEPLOYMENT_MODE check of the guard-off mode, its text kept as the refusal's message.

    In oss mode it returns at once; elsewhere it refuses private, loopback and link-local destinations and resolves
    the host, so it blocks.
    """
    try:
        validate_user_configured_service_url(url or "", field_name=field)
    except ValueError as e:
        raise EgressBlocked(
            "(not checked)",
            str(e),
            field=field,
            hint=hint,
            enforced=False,
            kind=_legacy_kind(url or "", e),
        ) from e


def _legacy_check_resolves() -> bool:
    """Whether _legacy_check looks the host up (blocking): validate_user_configured_service_url returns at once in oss
    mode (api/utils/url_security.py:21)."""
    return url_security.DEPLOYMENT_MODE != "oss"


def _check_url(
    url: str | None,
    *,
    field: str,
    hint: str,
    legacy_check: bool,
    schemes: tuple[str, ...],
    resolve: Callable[[str, int], Resolution] = _resolve,
) -> str | None:
    """The guard core shared by tool and service URLs; return the address the request must connect to, or None
    to connect as usual. Blocking: it resolves the host name.

    URL_GUARD_ENFORCE=true enforces whatever DEPLOYMENT_MODE says: the scheme must be one of ``schemes``, every
    address the host maps to must be public (one bad record blocks), and the returned one is the address to
    connect to, so the request does not resolve the name again. Guard off: the pre-existing DEPLOYMENT_MODE check
    runs, unchanged, when ``legacy_check`` (a path that never had it, MCP, passes False and gets no check).
    """
    if not url_guard_enforced():
        if legacy_check:
            _legacy_check(url, field, hint)
        return None
    host, addresses = _url_addresses(url, field, hint, schemes, resolve)
    _judge_addresses(host, addresses, field=field, hint=hint)
    return addresses[0]


def check_tool_url(
    url: str | None,
    *,
    field: str = "url",
    hint: str = _DEFAULT_HINT,
    legacy_check: bool = True,
) -> str | None:
    """Guard a tool URL (custom tools, transfer resolver, MCP): http and https only. See ``_check_url``; guard_egress
    runs it off the event loop."""
    return _check_url(
        url, field=field, hint=hint, legacy_check=legacy_check, schemes=_TOOL_SCHEMES
    )


def check_pbx_url_shape(
    url: str | None, *, field: str, path: re.Pattern[str]
) -> None:
    """Refuse a PBX endpoint whose shape could take the request elsewhere. No DNS, so it is safe on an event loop.

    In every mode a '?' or '#' is refused: it would let the value replace the path the platform appends. With the
    guard on the URL must also be http(s), have a host, carry no credentials and a path that matches ``path`` whole.
    """
    text = url or ""
    enforced = url_guard_enforced()
    try:
        parts = urlsplit(text)
        host = parts.hostname or "(none)"
    except ValueError:
        parts, host = None, "(unparseable)"

    def blocked(reason: str) -> EgressBlocked:
        return EgressBlocked(host, reason, field=field, hint=_PBX_HINT if enforced else _PBX_GUARD_OFF_HINT)

    if "?" in text or "#" in text:
        raise blocked(QUERY_OR_FRAGMENT_REFUSAL)
    if not enforced:
        return
    if parts is None:
        raise blocked("the URL cannot be parsed")
    if not text:
        raise blocked("the URL has no host")
    if parts.scheme not in _TOOL_SCHEMES:
        raise blocked(f"scheme '{parts.scheme}' is not one of {', '.join(_TOOL_SCHEMES)}")
    if not parts.hostname:
        raise blocked("the URL has no host")
    if "@" in parts.netloc:
        raise blocked(
            "the URL carries credentials (user:password@); set them in the configuration's own fields"
        )
    if not path.fullmatch(parts.path):
        raise blocked(f"the path '{parts.path}' is not the expected one")


def check_pbx_url(
    url: str | None, *, field: str, path: re.Pattern[str]
) -> "EgressTarget":
    """Guard a PBX endpoint a tenant sets (Asterisk ARI, VICIdial) and return where its connections go.

    Its lookups go through the service host cache: off an event loop a miss waits for DNS, on a loop it raises
    ``ServiceHostUnresolved`` (``guard_pbx_egress`` resolves the host off the loop and runs the check again).
    A public destination passes as for any tool URL. A private one passes only if the operator listed its address in
    URL_GUARD_PBX_ALLOWLIST (an address or range, with its port) and it is not in the set the list can never open; a
    host name passes only if every address it resolves to is public or listed.
    Guard off: the shape and the legacy DEPLOYMENT_MODE check tool URLs get (no lookup in oss mode), and the empty
    target.
    """
    check_pbx_url_shape(url, field=field, path=path)
    if not url_guard_enforced():
        _legacy_check(url, field, _DEFAULT_HINT)
        return EgressTarget()
    # the way the request will parse it; urlsplit in the shape check is more lenient
    parsed = _parse_url(url, field, _PBX_HINT)
    host = parsed.raw_host.decode("ascii").rstrip(".")
    try:
        entries = pbx_allowlist()
    except ValueError as e:
        logger.error(f"{PBX_ALLOWLIST_FLAG} is malformed, every PBX destination is refused: {e}")
        raise EgressBlocked(
            host,
            PBX_ALLOWLIST_MALFORMED_REFUSAL,
            field=field,
            hint=_PBX_HINT,
            kind=RefusalKind.OPERATOR,
        ) from e
    _, addresses = _url_addresses(
        url, field, _PBX_HINT, _TOOL_SCHEMES, _service_resolutions.resolve
    )
    port = _default_port(parsed)
    _judge_addresses(
        host,
        addresses,
        field=field,
        hint=_PBX_HINT,
        allows=lambda ip: not never_allowed(ip)
        and any(entry.matches_address(ip, port) for entry in entries),
        operator_can_open=lambda ip: not never_allowed(ip),
        refusal=PBX_NOT_ALLOWED_REFUSAL,
    )
    return EgressTarget(host, addresses[0])


def _egress_target(url: str, address: str | None) -> EgressTarget:
    """The target for a checked URL: no address (guard off) is the empty target."""
    if address is None:
        return EgressTarget()
    return EgressTarget(httpx.URL(url).raw_host.decode("ascii"), address)


def check_service_url(url: str | None, *, field: str) -> EgressTarget:
    """Guard a service URL (model providers, embeddings, STT/TTS endpoints) a tenant configured.

    Same rules as ``check_tool_url`` with ws and wss admitted, for the providers that connect by websocket. Off the
    loop it may wait for DNS unless the host's answer is cached; on an event loop a cache miss raises
    ``ServiceHostUnresolved`` (async callers build through ``build_resolving_service_hosts``). Guard off: the DEPLOYMENT_MODE check runs and the target is empty. ``url`` is the exact
    string the client receives: a caller whose client normalises the stored value passes the normalised one
    (``api.services.configuration.client_urls``).
    """
    address = _check_url(
        url,
        field=field,
        hint=_SERVICE_HINT,
        legacy_check=True,
        schemes=_SERVICE_SCHEMES,
        resolve=_service_resolutions.resolve,
    )
    return _egress_target(url, address)


async def build_resolving_service_hosts[T](
    builder: Callable[..., T], /, *args: Any, **kwargs: Any
) -> T:
    """Run a synchronous service builder on the event loop; each host its URL checks meet uncached is resolved off
    the loop, and the builder runs again. Every async caller of a builder that checks service URLs goes through it.

    A builder must check its URLs before it builds anything with side effects (a session, a cache): a re-run repeats
    what comes before the check. Guard off: no lookup, no miss, one run. Each run either meets a host this call has
    not resolved yet, or ends: a host it resolved and meets unresolved again stops the build.
    """
    resolved: set[_Key] = set()
    while True:
        try:
            return builder(*args, **kwargs)
        except ServiceHostUnresolved as miss:
            key = (miss.host, miss.port)
            if key in resolved:
                name = getattr(builder, "__name__", repr(builder))
                raise RuntimeError(
                    f"{name} met service host '{miss.host}' port {miss.port} unresolved again after resolving it"
                ) from miss
            await asyncio.to_thread(_service_resolutions.resolve, miss.host, miss.port)
            resolved.add(key)


async def guard_egress(
    url: str, *, field: str, hint: str, legacy_check: bool = True
) -> EgressTarget:
    """Guard ``url`` and return where its request goes; raises EgressBlocked (both modes). See check_tool_url."""
    address = await asyncio.to_thread(
        check_tool_url, url, field=field, hint=hint, legacy_check=legacy_check
    )
    return _egress_target(url, address)


async def guard_pbx_egress(
    url: str | None, *, field: str, path: re.Pattern[str]
) -> EgressTarget:
    """Guard a PBX endpoint and return where its connections go; raises EgressBlocked (both modes). See check_pbx_url.

    It runs on the loop: guard off in oss mode and a cached answer need no lookup, and a host the cache has not
    resolved is looked up in a worker thread before the check runs again (build_resolving_service_hosts). Guard off
    outside oss the legacy check resolves the host itself, so the whole check runs in a worker thread.
    """
    if not url_guard_enforced() and _legacy_check_resolves():
        return await asyncio.to_thread(check_pbx_url, url, field=field, path=path)
    return await build_resolving_service_hosts(check_pbx_url, url, field=field, path=path)
