"""Startup assertion of a cell role (VOZ-AC-B3-61, VOZ-AC-B6-52, VOZ-AC-B6-16, VOZ-AC-B5-91, VOZ-AC-B4-46b), and of the credential master key in every role. Fail closed, VOZ-AC-B0-28 output.

Light on purpose (no FastAPI import): the api lifespan calls it, and scripts/xpand/require_db_head.sh runs it as
`python -m api.services.runtime.cell_startup <role>` for every role, so arq and coordinators are covered too.
"""

import ipaddress
import os
import socket
import sys

from api.services.runtime.cell_state import is_cell, parse_call_k_p
from api.services.security import credential_box
from api.services.security.egress_flag import (
    CELL_APP_NETWORK,
    CELL_TURN_NETWORK,
    PBX_ALLOWLIST_FLAG,
    URL_GUARD_FLAG,
    parse_pbx_allowlist,
    url_guard_enforced,
)

# Levels at or above INFO. Anything else (DEBUG, TRACE, numbers, unknown names, unset) can log caller text.
_SAFE_LOG_LEVELS = {"INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}


class CellStartupError(RuntimeError):
    """VOZ-AC-B0-28 shape: stable ``code``, ``where``, non-empty ``reason`` and ``hint``."""

    def __init__(self, code: str, where: str, reason: str, hint: str):
        super().__init__(f"code={code} where={where} reason={reason} hint={hint}")


def _warn_if_credentials_in_clear(where: str) -> None:
    """Outside a cell a missing master key is allowed and said out loud (VOZ-N0-24c: credentials are then stored in
    clear). stderr, not loguru: this module stays light (require_db_head.sh runs it with any python on PATH)."""
    if credential_box.key_configured():
        return
    print(
        f"code=credentials_at_rest_plaintext where={where} reason={credential_box.ENV} is not set, so "
        f"credentials are stored in clear hint=set {credential_box.ENV} (key_id=base64 of 32 bytes) and run "
        "alembic upgrade head",
        file=sys.stderr,
    )


def _require_valid_master_key(where: str) -> None:
    """VOZ-AC-B6-16: refuse a missing or malformed master key, which would otherwise surface as a generic error at
    the first credential write. Validated uncached, so the check reads the environment as it is now, not a key
    cached earlier in this process."""
    try:
        credential_box.validate_master_key()
    except credential_box.MasterKeyInvalid as e:
        raise CellStartupError(
            e.code, where, f"{e.where}: {e.reason}", e.hint
        ) from None


def _own_addresses() -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Every address this container's host name resolves to: in a compose container, its address on each network it
    is attached to. A host name that does not resolve gives none."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None)
    except socket.gaierror:
        return []
    return [ipaddress.ip_address(info[4][0]) for info in infos]


def assert_cell_startup_config(where: str = "api.app") -> None:
    """Fail closed in a cell (CELL_ROLE set). Outside a cell only the credential master key is checked: a key that is
    set must be valid, a missing one is allowed and logged."""
    if not is_cell():
        _warn_if_credentials_in_clear(where)
        if credential_box.key_configured():
            _require_valid_master_key(where)
        return
    if not os.environ.get("DOGRAH_DEVOPS_SECRET"):
        raise CellStartupError(
            "devops_secret_missing",
            where,
            "DOGRAH_DEVOPS_SECRET is empty, so /api/v1/health/active-calls answers 503 and a deploy cannot drain",
            "set DOGRAH_DEVOPS_SECRET from the secrets store in the cell env",
        )
    # Unset is DEBUG (api/constants.py defaults it so).
    if os.environ.get("LOG_LEVEL", "DEBUG").upper() not in _SAFE_LOG_LEVELS:
        raise CellStartupError(
            "log_level_debug_in_cell",
            where,
            "LOG_LEVEL is below INFO or unset (unset means DEBUG), which logs caller text and phone numbers",
            "set LOG_LEVEL=INFO in the cell env",
        )
    try:
        parse_call_k_p(os.environ.get("CALL_K_P"))
    except ValueError as e:
        raise CellStartupError(
            "call_k_p_invalid",
            where,
            f"CALL_K_P is not an integer >= 1 ({e})",
            "set CALL_K_P to a positive integer, or unset it for the default of 4",
        ) from e
    _require_valid_master_key(where)
    # VOZ-AC-B5-91 / B0-30: a tool must never reach IMDS or the compose network. The egress guard
    # (api/services/security/egress_guard.py) enforces only under the rule in egress_flag.py, so anything else is a
    # cell with the control off.
    if not url_guard_enforced():
        raise CellStartupError(
            "url_guard_not_enforced",
            where,
            f"{URL_GUARD_FLAG} is not exactly 'true', so tools could reach cloud metadata (IMDS) and the Docker network",
            f"set {URL_GUARD_FLAG}=true in the cell env (docker-compose.cell.yaml sets it for every role)",
        )
    # VOZ-N0-43: a malformed operator allowlist would refuse every PBX endpoint, public ones included, at the first call;
    # fail here instead.
    try:
        entries = parse_pbx_allowlist(os.environ.get(PBX_ALLOWLIST_FLAG))
    except ValueError as e:
        raise CellStartupError(
            "pbx_allowlist_invalid",
            where,
            f"{PBX_ALLOWLIST_FLAG} is malformed ({e}), so every PBX endpoint would be refused, public ones included",
            f"fix {PBX_ALLOWLIST_FLAG}: comma-separated IPv4 address or CIDR[:port], or [IPv6 address or CIDR][:port] "
            "(host names are not accepted); "
            "leave it empty to refuse every private PBX destination",
        ) from e
    # NEVER_ALLOWED keeps the allowlist off the cell's own networks only while they are the pinned subnets: a cell whose
    # networks predate docker-compose.cell.yaml's ipam keeps Docker's subnets, which an entry may cover. This role's
    # own addresses are checked (not the whole network); nothing is looked up when the list is empty.
    for address in _own_addresses() if entries else ():
        for entry in entries:
            if entry.covers(address):
                raise CellStartupError(
                    "pbx_allowlist_covers_cell_network",
                    where,
                    f"{PBX_ALLOWLIST_FLAG} entry {entry.network} covers {address}, an address of this cell role, so "
                    "tenants could reach the cell's own services",
                    f"the cell's Docker networks are not the pinned ones ({CELL_APP_NETWORK}, {CELL_TURN_NETWORK}): "
                    "recreate them (docker compose -f docker-compose.yaml -f docker-compose.cell.yaml down, then up), "
                    "or narrow the entry",
                )
    # VOZ-AC-B4-46b: without the secret a cell refuses every answer URL (callback_auth.require_answer_url_token),
    # so every answered outbound call would drop while the cell reports healthy.
    if not os.environ.get("TELEPHONY_WS_TOKEN_SECRET"):
        raise CellStartupError(
            "telephony_ws_token_secret_missing",
            where,
            "TELEPHONY_WS_TOKEN_SECRET is empty, so the cell refuses every answer URL and every answered outbound call drops",
            "set TELEPHONY_WS_TOKEN_SECRET from the secrets store in the cell env (docker-compose.cell.yaml requires it for every role)",
        )
    # Durations are not checked here: the gate in scripts/xpand/require_db_head.sh owns them for every role.


def main(where: str) -> int:
    try:
        assert_cell_startup_config(where)
    except CellStartupError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "cell_startup"))
