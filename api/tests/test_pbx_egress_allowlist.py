"""VOZ-N0-43: operator PBX allowlist for the ARI/Vicidial endpoints (finding 96a9a47f2d7b)."""

import ipaddress

import pytest

from api.services.security.egress_flag import PbxAllowEntry, never_allowed, parse_pbx_allowlist


@pytest.fixture(autouse=True)
def no_operator_allowlist(monkeypatch):
    monkeypatch.delenv("URL_GUARD_PBX_ALLOWLIST", raising=False)  # each test sets the list it needs


def test_parse_allowlist_examples():  # red: ImportError
    assert parse_pbx_allowlist(
        "pbx.example.com, 10.20.0.0/16:8088 ,[fd12:3456::/64]:8089, 192.168.1.7, PBX2.Example.COM.:5038"
    ) == (
        PbxAllowEntry(host="pbx.example.com", network=None, port=None),
        PbxAllowEntry(host=None, network=ipaddress.ip_network("10.20.0.0/16"), port=8088),
        PbxAllowEntry(host=None, network=ipaddress.ip_network("fd12:3456::/64"), port=8089),
        PbxAllowEntry(host=None, network=ipaddress.ip_network("192.168.1.7/32"), port=None),
        PbxAllowEntry(host="pbx2.example.com", network=None, port=5038),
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
        parse_pbx_allowlist(f"pbx.ok.example, {entry}")
    assert repr(entry) in str(e.value)


# Written out, not read from NEVER_ALLOWED: a parametrization over the tuple loses a case when an entry is dropped.
NEVER_ALLOWED_NETWORKS = [
    "0.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "224.0.0.0/4", "255.255.255.255/32",
    "::/96", "::ffff:0:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32",
    "fe80::/10", "ff00::/8", "fd00:ec2::254/128", "198.18.0.0/24", "198.18.1.0/24",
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
    net, name = parse_pbx_allowlist("10.20.0.0/16:8088, pbx.internal")
    assert net.matches_address(ipaddress.ip_address("10.20.0.5"), 8088)
    assert not net.matches_address(ipaddress.ip_address("10.20.0.5"), 5038)
    assert not net.matches_address(ipaddress.ip_address("10.21.0.5"), 8088)
    assert net.matches_address(ipaddress.ip_address("::ffff:10.20.0.5"), 8088)
    assert name.matches_host("pbx.internal", 1234) and not name.matches_host("pbx.internal.evil.example", 1234)


def test_cell_network_constants_match_the_overlay():  # red: ImportError, then KeyError until the overlay pins them
    from api.services.security.egress_flag import CELL_APP_NETWORK, CELL_TURN_NETWORK
    from api.tests.support.cell_overlay import overlay_source

    networks = overlay_source()["networks"]
    subnet = lambda name: ipaddress.ip_network(networks[name]["ipam"]["config"][0]["subnet"])
    assert (subnet("app-network"), subnet("turn-net")) == (CELL_APP_NETWORK, CELL_TURN_NETWORK)
