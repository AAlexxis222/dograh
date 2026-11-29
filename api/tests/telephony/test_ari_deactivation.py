"""Auto-deactivation and log-throttling policy for ARI connections.

These cover the accounting only — no sockets and no database. The point of the
policy is that a permanently broken customer PBX stops being retried (and stops
emitting one ERROR per attempt) without an operator intervening.
"""

import re
import socket
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from api.errors.failure import DograhFailure, ErrorSource, ErrorType
from api.services.security.egress_guard import _UNRESOLVED, EgressBlocked, RefusalKind, check_pbx_url
from api.services.telephony import ari_manager


class _FakeDBClient:
    def __init__(self):
        self.deactivated = []
        self.reactivated = []
        self.rows = []

    async def list_active_telephony_configurations_by_provider(self, provider):
        return self.rows

    async def set_telephony_configuration_inactive(
        self, config_id, organization_id, reason
    ):
        self.deactivated.append((config_id, organization_id, reason))
        return True

    async def set_telephony_configuration_active(self, config_id, organization_id):
        self.reactivated.append((config_id, organization_id))
        return True


@pytest.fixture
def clock(monkeypatch):
    """Replace the module's ``time`` reference so only ari_manager is affected."""
    now = [1000.0]
    monkeypatch.setattr(ari_manager, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


@pytest.fixture
def db(monkeypatch):
    fake = _FakeDBClient()
    monkeypatch.setattr(ari_manager, "db_client", fake)
    return fake


@pytest.fixture
def logged(monkeypatch):
    captured = []
    monkeypatch.setattr(
        ari_manager,
        "log_failure",
        lambda failure, **context: captured.append((failure, context)),
    )
    return captured


def _connection() -> ari_manager.ARIConnection:
    return ari_manager.ARIConnection(
        organization_id=42,
        telephony_configuration_id=7,
        ari_endpoint="http://pbx.example.com:8088",
        app_name="dograh",
        app_password="secret",
        ws_client_name="dograh_ws",
    )


def _permanent_failure() -> DograhFailure:
    return DograhFailure(
        source=ErrorSource.TELEPHONY,
        type=ErrorType.CONFIG_ERROR,
        code="ari-401",
        internal_message="server rejected WebSocket connection: HTTP 401",
        external_message="Check your telephony configuration and credentials.",
        provider="ari",
        error_owner="user",
        retryable=False,
    )


def _transient_failure() -> DograhFailure:
    return DograhFailure(
        source=ErrorSource.TELEPHONY,
        type=ErrorType.PROVIDER_ERROR,
        code="ari-connection",
        internal_message="ConnectionClosed: 1006",
        external_message="The external telephony service is temporarily unavailable.",
        provider="ari",
        error_owner="user",
        retryable=True,
    )


@pytest.mark.asyncio
async def test_permanent_failure_deactivates_at_threshold(clock, db, logged):
    conn = _connection()

    for _ in range(ari_manager._PERMANENT_FAILURE_THRESHOLD - 1):
        await conn._record_failure(_permanent_failure())
    assert db.deactivated == []
    assert conn._running is False  # never started; deactivation must not flip it

    await conn._record_failure(_permanent_failure())

    assert len(db.deactivated) == 1
    config_id, organization_id, reason = db.deactivated[0]
    assert (config_id, organization_id) == (7, 42)
    assert reason.startswith("ari-401:")


@pytest.mark.asyncio
async def test_transient_failure_waits_for_the_full_window(clock, db, logged):
    conn = _connection()

    # Far more attempts than the permanent threshold, but still inside the window.
    for _ in range(20):
        await conn._record_failure(_transient_failure())
        clock[0] += 60
    assert db.deactivated == []

    clock[0] += ari_manager._TRANSIENT_FAILURE_WINDOW
    await conn._record_failure(_transient_failure())

    assert len(db.deactivated) == 1
    assert db.deactivated[0][2].startswith("ari-connection:")


@pytest.mark.asyncio
async def test_repeated_identical_failures_are_logged_once_per_interval(
    clock, db, logged
):
    conn = _connection()

    for _ in range(4):
        await conn._record_failure(_permanent_failure())
    assert len(logged) == 1

    # A different failure code is always worth a line.
    await conn._record_failure(_transient_failure())
    assert len(logged) == 2

    # Same code again, still inside the interval.
    await conn._record_failure(_transient_failure())
    assert len(logged) == 2

    clock[0] += ari_manager._FAILURE_LOG_INTERVAL
    await conn._record_failure(_transient_failure())
    assert len(logged) == 3


@pytest.mark.asyncio
async def test_stable_connection_clears_the_streak_without_touching_the_flag(
    clock, db, logged
):
    conn = _connection()
    conn._consecutive_failures = 3
    conn._failing_since = clock[0]
    conn._reconnect_delay = 128

    await conn._note_stable_connection()

    assert conn._consecutive_failures == 0
    assert conn._failing_since is None
    assert conn._reconnect_delay == 1
    # Deactivation is one-way — a worker must never re-enable a row itself.
    assert db.reactivated == []


@pytest.mark.asyncio
async def test_stable_connection_resets_the_permanent_streak(clock, db, logged):
    conn = _connection()

    for _ in range(ari_manager._PERMANENT_FAILURE_THRESHOLD - 1):
        await conn._record_failure(_permanent_failure())
    await conn._note_stable_connection()

    # The streak restarts, so one more failure must not trip the threshold.
    await conn._record_failure(_permanent_failure())
    assert db.deactivated == []


@pytest.mark.asyncio
async def test_failed_deactivation_write_keeps_the_connection_running(
    clock, logged, monkeypatch
):
    class _BrokenDBClient(_FakeDBClient):
        async def set_telephony_configuration_inactive(self, *_args, **_kwargs):
            raise RuntimeError("database unavailable")

    monkeypatch.setattr(ari_manager, "db_client", _BrokenDBClient())
    conn = _connection()
    conn._running = True

    for _ in range(ari_manager._PERMANENT_FAILURE_THRESHOLD):
        await conn._record_failure(_permanent_failure())

    # Parking failed, so the loop must keep retrying rather than exit silently.
    assert conn._running is True


@pytest.mark.asyncio
async def test_immediate_clean_close_is_accounted_as_a_failure(
    clock, db, logged, monkeypatch
):
    """A normal close raises nothing, so the loop must notice it explicitly."""
    conn = _connection()
    conn._running = True

    async def _connect_and_listen():
        # Accept, then close cleanly well inside the stability threshold.
        clock[0] += 1
        conn._last_connection_stable = False
        if conn._consecutive_failures >= ari_manager._PERMANENT_FAILURE_THRESHOLD:
            conn._running = False

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(conn, "_connect_and_listen", _connect_and_listen)
    monkeypatch.setattr(ari_manager.asyncio, "sleep", _no_sleep)

    await conn._connection_loop()

    assert conn._consecutive_failures > 0
    assert logged[0][0].code == "ari-closed-immediately"
    # Backoff must have grown rather than spinning at the initial delay.
    assert conn._reconnect_delay > 1


def _row(config_id: int, ws_client_name: str = "dograh_ws") -> SimpleNamespace:
    return SimpleNamespace(
        id=config_id,
        organization_id=100 + config_id,
        credentials={
            "ari_endpoint": "http://pbx.example.com:8088",
            "app_name": "dograh",
            "app_password": "secret",
            "ws_client_name": ws_client_name,
        },
    )


@pytest.mark.asyncio
async def test_missing_ws_client_name_parks_the_config(clock, db, logged):
    """The socket would connect, but externalMedia audio can never be set up."""
    db.rows = [_row(1, ws_client_name=""), _row(2)]
    manager = ari_manager.ARIManager()

    configs = await manager._load_ari_configs()

    # The broken row is dropped from the active set; the healthy one survives.
    assert [c["telephony_configuration_id"] for c in configs] == [2]
    assert len(db.deactivated) == 1
    config_id, organization_id, reason = db.deactivated[0]
    assert (config_id, organization_id) == (1, 101)
    assert reason.startswith("ari-missing-ws-client-name:")
    assert logged[0][0].code == "ari-missing-ws-client-name"


@pytest.mark.asyncio
async def test_missing_ws_client_name_parks_on_the_first_look(clock, db, logged):
    """No streak to build: re-reading the row can only reach the same verdict."""
    db.rows = [_row(1, ws_client_name="")]
    manager = ari_manager.ARIManager()

    await manager._load_ari_configs()

    assert len(db.deactivated) == 1


@pytest.mark.asyncio
async def test_failed_park_write_leaves_the_row_for_the_next_refresh(
    clock, logged, monkeypatch
):
    class _BrokenDBClient(_FakeDBClient):
        async def set_telephony_configuration_inactive(self, *_args, **_kwargs):
            raise RuntimeError("database unavailable")

    broken = _BrokenDBClient()
    broken.rows = [_row(1, ws_client_name="")]
    monkeypatch.setattr(ari_manager, "db_client", broken)
    manager = ari_manager.ARIManager()

    # Still excluded, so no half-working connection is started meanwhile, and
    # nothing was recorded — the row returns next refresh and the write retries.
    assert await manager._load_ari_configs() == []
    assert broken.deactivated == []


def test_validation_failures_are_throttled_per_config(clock):
    manager = ari_manager.ARIManager()

    assert manager._should_log_validation_failure(1, "ari-missing-ws-client-name")
    assert not manager._should_log_validation_failure(1, "ari-missing-ws-client-name")

    # A different config is tracked independently.
    assert manager._should_log_validation_failure(2, "ari-missing-ws-client-name")

    # A different code for the same config is worth a line.
    assert manager._should_log_validation_failure(1, "ari-incomplete-config")

    clock[0] += ari_manager._FAILURE_LOG_INTERVAL
    assert manager._should_log_validation_failure(1, "ari-incomplete-config")


@pytest.mark.asyncio
async def test_removing_a_connection_drops_its_validation_log_slots(clock, db):
    manager = ari_manager.ARIManager()
    conn = _connection()  # config 7
    conn.stop = AsyncMock()
    manager._connections[conn.connection_key] = conn
    for slot in [(7, "ari-missing-ws-client-name"), (7, "ari-incomplete-config"), (8, "ari-incomplete-config")]:
        manager._should_log_validation_failure(*slot)

    await manager._refresh_connections()  # no active rows: config 7 is removed

    conn.stop.assert_awaited_once()
    assert list(manager._validation_log_state) == [(8, "ari-incomplete-config")]


@pytest.mark.asyncio
async def test_stored_endpoint_with_query_or_fragment_is_parked(clock, db, logged):  # red: config kept active
    row = _row(1)
    row.credentials["ari_endpoint"] = "http://169.254.169.254/latest/meta-data/x?"
    db.rows = [row, _row(2)]
    configs = await ari_manager.ARIManager()._load_ari_configs()
    assert [c["telephony_configuration_id"] for c in configs] == [2]
    assert db.deactivated[0][2].startswith("ari-endpoint-refused:")


@pytest.mark.asyncio
async def test_stored_vicidial_url_with_query_drops_the_external_pbx(clock, db, logged, monkeypatch):  # red: kept
    monkeypatch.setattr(ari_manager, "external_pbx_integrations_enabled", AsyncMock(return_value=True))
    row = _row(1)
    row.credentials["external_pbx"] = {"type": "vicidial", "agent_api": {
        "url": "https://vici.example.com/agc/api.php?function=x", "username": "u", "password": "p"}, "non_agent_api": None}
    db.rows = [row]
    configs = await ari_manager.ARIManager()._load_ari_configs()
    assert configs[0]["external_pbx"] is None and db.deactivated == []  # the call path keeps working without the PBX
    assert logged[0][0].code == "ari-external-pbx-url-refused" and logged[0][0].retryable is False


@pytest.mark.asyncio
async def test_refused_endpoint_parks_at_the_permanent_threshold(clock, db, logged, monkeypatch):
    conn = _connection()
    conn._running = True
    attempts = [0]

    async def _connect_and_listen():
        attempts[0] += 1
        if attempts[0] > ari_manager._PERMANENT_FAILURE_THRESHOLD:
            conn._running = False
            return
        raise EgressBlocked("pbx.example.com", "refused in this test", field="ari_endpoint", hint="h")

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(conn, "_connect_and_listen", _connect_and_listen)
    monkeypatch.setattr(ari_manager.asyncio, "sleep", _no_sleep)
    await conn._connection_loop()
    failure = logged[0][0]
    assert failure.code == "ari-endpoint-refused" and failure.type == ErrorType.CONFIG_ERROR and failure.retryable is False
    assert len(db.deactivated) == 1  # parked by the permanent threshold, not after the 3600 s transient window


@pytest.mark.asyncio
async def test_unresolved_endpoint_does_not_park_at_the_permanent_threshold(clock, db, logged, monkeypatch):  # red: parked at the 5th
    conn = _connection()
    conn._running = True
    attempts = [0]

    async def _connect_and_listen():
        attempts[0] += 1
        if attempts[0] > ari_manager._PERMANENT_FAILURE_THRESHOLD:
            conn._running = False
            return
        raise EgressBlocked(
            "pbx.example.com", _UNRESOLVED, field="ari_endpoint", hint="h", kind=RefusalKind.UNRESOLVED
        )

    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(conn, "_connect_and_listen", _connect_and_listen)
    monkeypatch.setattr(ari_manager.asyncio, "sleep", _no_sleep)
    await conn._connection_loop()
    assert db.deactivated == []  # a DNS failure is transient, as it was before the guard (socket.gaierror)
    assert logged[0][0].code == "ari-endpoint-unresolved" and logged[0][0].retryable is True


def _pbx_refusal(url):
    """The EgressBlocked the real PBX check raises for ``url`` (the tests set the guard and the allowlist)."""
    with pytest.raises(EgressBlocked) as e:
        check_pbx_url(url, field="ari_endpoint", path=re.compile(r"/?"))
    return e.value


@pytest.fixture
def operator_and_dns_refusals(enforced, no_operator_allowlist, monkeypatch):
    """(unresolved, operator) refusals from the real guard: a name that does not resolve, an unlisted private address."""
    def no_such_host(*a, **k):
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    monkeypatch.setattr("socket.getaddrinfo", no_such_host)
    return _pbx_refusal("http://pbx.missing.example:8088"), _pbx_refusal("http://10.20.0.5:8088")


async def _run_loop(conn, monkeypatch, clock, refusals):
    """Drive _connection_loop through ``refusals`` in order, the clock advancing by each backoff sleep."""
    pending = list(refusals)

    async def _connect_and_listen():
        if not pending:
            conn._running = False
            return
        raise pending.pop(0)

    async def _sleep(seconds):
        clock[0] += seconds

    conn._running = True
    monkeypatch.setattr(conn, "_connect_and_listen", _connect_and_listen)
    monkeypatch.setattr(ari_manager.asyncio, "sleep", _sleep)
    await conn._connection_loop()


@pytest.mark.asyncio
async def test_endpoint_the_operator_has_not_allowed_is_never_parked(
    clock, db, logged, monkeypatch, operator_and_dns_refusals
):  # red: parked at the permanent threshold
    _, operator = operator_and_dns_refusals
    conn = _connection()
    monkeypatch.setattr(conn, "_max_reconnect_delay", 1)  # every attempt inside one log interval
    await _run_loop(conn, monkeypatch, clock, [operator] * (3 * ari_manager._PERMANENT_FAILURE_THRESHOLD))
    assert db.deactivated == [] and conn._consecutive_failures == 0 and conn._failing_since is None
    assert [failure.code for failure, _ in logged] == ["ari-endpoint-not-allowed"]  # rate-limited: one line


@pytest.mark.asyncio
async def test_operator_refusals_break_the_transient_window_of_a_dns_streak(
    clock, db, logged, monkeypatch, operator_and_dns_refusals
):  # red: parked
    unresolved, operator = operator_and_dns_refusals
    conn = _connection()
    # 25 backoff sleeps (1, 2, 4 ... capped at 300 s) wait longer than the transient window.
    await _run_loop(conn, monkeypatch, clock, [unresolved] + [operator] * 25 + [unresolved])
    assert db.deactivated == []
    assert clock[0] - 1000.0 > ari_manager._TRANSIENT_FAILURE_WINDOW


@pytest.mark.asyncio
async def test_alternating_operator_and_dns_refusals_stay_rate_limited(
    clock, db, logged, monkeypatch, operator_and_dns_refusals
):  # red: one line per attempt
    unresolved, operator = operator_and_dns_refusals
    conn = _connection()
    monkeypatch.setattr(conn, "_max_reconnect_delay", 1)  # ten attempts inside one log interval
    await _run_loop(conn, monkeypatch, clock, [unresolved, operator] * 5)
    assert [failure.code for failure, _ in logged] == ["ari-endpoint-unresolved", "ari-endpoint-not-allowed"]
    assert db.deactivated == []


@pytest.mark.asyncio
async def test_vicidial_url_and_incomplete_config_failures_keep_their_own_log_slots(clock, db, logged, monkeypatch):
    # red: the two codes overwrite one slot per config, so both re-log on every refresh
    monkeypatch.setattr(ari_manager, "external_pbx_integrations_enabled", AsyncMock(return_value=True))
    row = _row(1)
    row.credentials["app_password"] = ""
    row.credentials["external_pbx"] = {"type": "vicidial", "agent_api": {
        "url": "https://vici.example.com/agc/api.php?function=x", "username": "u", "password": "p"}}
    db.rows = [row]
    manager = ari_manager.ARIManager()
    for _ in range(3):  # three refreshes, 60 s apart, inside one log interval
        await manager._load_ari_configs()
        clock[0] += 60
    assert [failure.code for failure, _ in logged] == ["ari-external-pbx-url-refused", "ari-incomplete-config"]
