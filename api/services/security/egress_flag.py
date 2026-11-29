"""The URL guard flag (VOZ-AC-B5-91) and the operator PBX allowlist (VOZ-N0-43): their names and their rules, in one place.

Standard library only: the cell start check (api/services/runtime/cell_startup.py) imports it and must stay light.
"""

import ipaddress
import os
from dataclasses import dataclass

# The guard has its own flag, so a cell (DEPLOYMENT_MODE=oss) can enforce it without changing the other branches
# that mode governs.
URL_GUARD_FLAG = "URL_GUARD_ENFORCE"


def url_guard_enforced() -> bool:
    """Read at call time; only the exact value "true" enforces, anything else is the guard off."""
    return os.environ.get(URL_GUARD_FLAG) == "true"


# PBX endpoints (Asterisk ARI, VICIdial) a tenant may reach on a private network. Set by the operator, never by the
# tenant: IP addresses and CIDR ranges with an optional port, comma separated; host names are not accepted, because whoever
# controls a name's DNS would choose the internal address. Empty: every private PBX destination is refused.
PBX_ALLOWLIST_FLAG = "URL_GUARD_PBX_ALLOWLIST"

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

# The cell's own Docker networks (docker-compose.cell.yaml, networks.app-network and networks.turn-net). They are pinned
# there so the allowlist can never open them: a tenant would reach postgres or redis by address. 198.18.0.0/15 is the
# RFC 2544 benchmarking block, which no customer LAN, Docker pool or AWS default VPC uses. A test compares both.
CELL_APP_NETWORK = ipaddress.ip_network("198.18.0.0/24")
CELL_TURN_NETWORK = ipaddress.ip_network("198.18.1.0/24")

# Never opened by the allowlist, whatever the operator writes: "this network", loopback, link-local (AWS/GCP/Azure metadata
# at 169.254.169.254), multicast and broadcast, the two cloud metadata addresses outside link-local (Alibaba Cloud
# 100.100.100.200, Oracle Cloud 192.0.0.192), the IPv6 link-local and multicast ranges and the AWS IMDS IPv6 address, the
# IPv6 forms that carry an IPv4 inside (NAT64, 6to4, Teredo, IPv4-compatible and IPv4-translated: opening them would
# open any IPv4 they wrap, IMDS included), and the cell's own networks.
NEVER_ALLOWED: tuple[IPNetwork, ...] = tuple(
    ipaddress.ip_network(n)
    for n in (
        "0.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4", "255.255.255.255/32",
        "100.100.100.200/32", "192.0.0.192/32",
        "::/96", "::ffff:0:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32",
        "fe80::/10", "ff00::/8", "fd00:ec2::254/128",
    )
) + (CELL_APP_NETWORK, CELL_TURN_NETWORK)

def _judged_as(ip: IPAddress) -> IPAddress:
    """An IPv4-mapped IPv6 address is the IPv4 address it wraps."""
    if ip.version == 6 and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


@dataclass(frozen=True)
class PbxAllowEntry:
    network: IPNetwork
    port: int | None  # None: any port

    def covers(self, ip: IPAddress) -> bool:
        """The address is in the entry's range, whatever the port."""
        # A version mismatch is simply "not in": ipaddress does not raise for `in`.
        return _judged_as(ip) in self.network

    def matches_address(self, ip: IPAddress, port: int) -> bool:
        return self.covers(ip) and (self.port is None or self.port == port)


def never_allowed(ip: IPAddress) -> bool:
    ip = _judged_as(ip)
    return any(ip in network for network in NEVER_ALLOWED)


def _parse_port(text: str) -> int:
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= 65535):
        raise ValueError("the port is not a number from 1 to 65535")
    return int(text)


def _split_port(entry: str) -> tuple[str, int | None, bool]:
    """(address or range, port, bracketed) of one entry. Only a bracketed IPv6 takes a port, because `fd12::1:8088` is
    itself an address."""
    if entry.startswith("["):
        close = entry.find("]")
        rest = entry[close + 1:] if close != -1 else None
        if rest is None or not (rest == "" or rest.startswith(":")):
            raise ValueError("expected [IPv6 address or CIDR] or [IPv6 address or CIDR]:port")
        return entry[1:close], (_parse_port(rest[1:]) if rest else None), True
    if entry.count(":") == 1:
        target, port = entry.split(":")
        return target, _parse_port(port), False
    return entry, None, False


def _parse_network(target: str) -> IPNetwork | None:
    try:
        network = ipaddress.ip_network(target, strict=True)
    except ValueError:
        return None
    if network.version == 6 and network.network_address.ipv4_mapped is not None:
        raise ValueError("an IPv4-mapped IPv6 address is written as the IPv4 address")
    for blocked in NEVER_ALLOWED:
        if network.version == blocked.version and network.overlaps(blocked):
            raise ValueError(f"it overlaps {blocked}, which is never opened (loopback, link-local, metadata, multicast, IPv6 forms that wrap an IPv4, the cell's own networks)")
    return network


def _parse_entry(entry: str) -> PbxAllowEntry:
    target, port, bracketed = _split_port(entry)
    network = _parse_network(target)
    if network is None:
        raise ValueError(
            "not an IP address or CIDR range (host bits must be zero); host names are not accepted: "
            "list the PBX's address or range"
        )
    if bracketed and network.version != 6:
        raise ValueError("between brackets only an IPv6 address or CIDR range is allowed")
    return PbxAllowEntry(network=network, port=port)


def parse_pbx_allowlist(raw: str | None) -> tuple[PbxAllowEntry, ...]:
    """Comma separated entries, trimmed, empty ones ignored. The first bad entry raises ValueError naming repr(entry)."""
    entries = []
    for entry in (part.strip() for part in (raw or "").split(",")):
        if not entry:
            continue
        try:
            entries.append(_parse_entry(entry))
        except ValueError as e:
            raise ValueError(f"{PBX_ALLOWLIST_FLAG} entry {entry!r}: {e}") from None
    return tuple(entries)


def pbx_allowlist() -> tuple[PbxAllowEntry, ...]:
    """Read at call time, like url_guard_enforced(); a malformed value raises ValueError."""
    return parse_pbx_allowlist(os.environ.get(PBX_ALLOWLIST_FLAG))
