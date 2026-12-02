"""Tests of the no-fixture guard in api/tests/db_fixture_guard.py.

They drive the guard's real listener and hook wrappers with stand-in items,
connections and reports, so they need no database. Each stand-in test runs
inside `_running`, which makes it the guard's running test the way pytest does;
the test that holds these checks is never the one the guard flags.
"""

import asyncio
from contextlib import contextmanager, suppress
from types import SimpleNamespace

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from api.constants import APP_ROOT_DIR
from api.tests import db_fixture_guard as guard
from api.tests.db_urls import get_test_db_name

GUARD_MESSAGE = "connected to the test database without the setup_test_database fixture"


def _item(*fixturenames: str) -> SimpleNamespace:
    """A stand-in pytest item with the fixture closure the guard reads."""
    return SimpleNamespace(
        nodeid="tests/test_stand_in.py::test_stand_in",
        fixturenames=list(fixturenames),
        stash=pytest.Stash(),
    )


def _connection(database: str) -> SimpleNamespace:
    """A stand-in for what engine_connect hands its listeners."""
    url = make_url(f"postgresql+asyncpg://localhost:5432/{database}")
    return SimpleNamespace(engine=SimpleNamespace(url=url))


@contextmanager
def _running(item):
    """Run `item` through the guard's runtest-protocol wrapper, as pytest does."""
    protocol = guard.pytest_runtest_protocol(item, None)
    next(protocol)
    try:
        yield item
    finally:
        with suppress(StopIteration):
            protocol.send(None)


def _connect_to_test_db() -> None:
    guard._check_test_database_dependency(_connection(get_test_db_name()))


def _published_report(item, when: str, outcome: str = "passed") -> pytest.TestReport:
    """The report pytest publishes for one phase, after the guard's makereport wrapper."""
    report = pytest.TestReport(
        item.nodeid,
        ("tests/test_stand_in.py", 0, "test_stand_in"),
        {},
        outcome,
        None if outcome == "passed" else "outcome of the test itself",
        when,
    )
    wrapper = guard.pytest_runtest_makereport(item, SimpleNamespace(when=when))
    next(wrapper)
    with pytest.raises(StopIteration) as done:
        wrapper.send(report)
    return done.value.value


def _flagged(item) -> bool:
    return guard._db_without_fixture in item.stash


def _call_from(filename, fn):
    """Call `fn` from a frame whose code says it lives in `filename`."""
    namespace = {"fn": fn}
    exec(compile("def caller():\n    return fn()\n", str(filename), "exec"), namespace)
    return namespace["caller"]()


def test_connection_to_test_db_without_fixture_stashes_the_caller():
    item = _item("tmp_path")
    with _running(item):
        _connect_to_test_db()
    assert item.stash.get(guard._db_without_fixture, "")


def test_passed_call_of_a_flagged_test_is_reported_failed_once():
    item = _item()
    with _running(item):
        _connect_to_test_db()
        call = _published_report(item, "call")
        teardown = _published_report(item, "teardown")
    assert call.failed
    assert GUARD_MESSAGE in str(call.longrepr)
    assert teardown.passed


def test_test_with_the_fixture_is_not_flagged():
    item = _item("setup_test_database", "db_session")
    with _running(item):
        _connect_to_test_db()
        call = _published_report(item, "call")
    assert not _flagged(item)
    assert call.passed


def test_connection_to_another_database_is_not_flagged():
    item = _item()
    with _running(item):
        guard._check_test_database_dependency(_connection("postgres"))
        call = _published_report(item, "call")
    assert not _flagged(item)
    assert call.passed


def test_listener_is_registered_on_every_engine():
    assert event.contains(Engine, "engine_connect", guard._check_test_database_dependency)


def test_first_app_frame_names_the_application_code_that_connected():
    app_file = APP_ROOT_DIR / "services" / "stand_in_reader.py"
    assert _call_from(app_file, guard._first_app_frame) == f"{app_file.as_posix()}:2 in caller"


def test_first_app_frame_without_application_code_is_unknown():
    assert guard._first_app_frame() == "unknown caller"


def test_frame_without_a_file_is_not_app_code_even_from_the_app_directory(monkeypatch):
    # CI runs pytest from api/: a relative name like "<string>" must not resolve into it.
    monkeypatch.chdir(APP_ROOT_DIR)
    assert _call_from("<string>", guard._first_app_frame) == "unknown caller"


def test_library_frame_of_a_checkout_under_a_directory_named_api_is_not_app_code():
    # A venv inside a checkout at /srv/api/dograh: its frames contain "/api/".
    library_file = "/srv/api/dograh/.venv/lib/python3.13/site-packages/sqlalchemy/engine/base.py"
    app_file = APP_ROOT_DIR / "services" / "stand_in_reader.py"
    found = _call_from(app_file, lambda: _call_from(library_file, guard._first_app_frame))
    assert found == f"{app_file.as_posix()}:2 in caller"


def test_conftest_frame_is_not_app_code():
    # api/conftest.py lives in the app directory, outside tests/: only its name excludes it.
    conftest = APP_ROOT_DIR / "conftest.py"
    app_file = APP_ROOT_DIR / "services" / "stand_in_reader.py"
    found = _call_from(app_file, lambda: _call_from(conftest, guard._first_app_frame))
    assert found == f"{app_file.as_posix()}:2 in caller"


# Ownership: only code the running test started counts.


async def _connect_to_test_db_later() -> None:
    await asyncio.sleep(0)
    _connect_to_test_db()


async def test_task_left_behind_by_an_earlier_test_fails_no_test():
    earlier, current = _item(), _item()
    with _running(earlier):
        left_behind = asyncio.create_task(_connect_to_test_db_later())
    with _running(current):
        await left_behind
    assert not _flagged(current)
    assert not _flagged(earlier)


async def test_async_test_connecting_itself_is_flagged():
    item = _item()
    with _running(item):
        await _connect_to_test_db_later()
    assert _flagged(item)


async def test_task_spawned_by_the_running_test_is_flagged():
    item = _item()
    with _running(item):
        await asyncio.create_task(_connect_to_test_db_later())
    assert _flagged(item)


async def test_thread_that_did_not_copy_the_context_falls_back_to_the_running_test():
    item = _item()
    with _running(item):
        await asyncio.get_running_loop().run_in_executor(None, _connect_to_test_db)
    assert _flagged(item)


# One report per violation, never on top of a phase that did not pass.


def test_skipped_call_stays_skipped_and_teardown_stays_green():
    item = _item()
    with _running(item):
        _connect_to_test_db()
        call = _published_report(item, "call", "skipped")
        teardown = _published_report(item, "teardown")
    assert call.skipped
    assert teardown.passed


def test_failed_call_gets_no_second_failure_at_teardown():
    item = _item()
    with _running(item):
        _connect_to_test_db()
        call = _published_report(item, "call", "failed")
        teardown = _published_report(item, "teardown")
    assert call.failed
    assert GUARD_MESSAGE not in str(call.longrepr)
    assert teardown.passed


def test_connection_after_the_reported_call_leaves_teardown_green():
    # A fixture teardown that connects again once the call report took the violation.
    item = _item()
    with _running(item):
        _connect_to_test_db()
        call = _published_report(item, "call")
        _connect_to_test_db()
        teardown = _published_report(item, "teardown")
    assert call.failed
    assert teardown.passed


def test_skipped_setup_leaves_teardown_green():
    item = _item()
    with _running(item):
        _connect_to_test_db()
        setup = _published_report(item, "setup", "skipped")
        teardown = _published_report(item, "teardown")
    assert setup.skipped
    assert teardown.passed


def test_violation_during_a_passing_setup_fails_the_call():
    item = _item()
    with _running(item):
        _connect_to_test_db()
        setup = _published_report(item, "setup")
        call = _published_report(item, "call")
    assert setup.passed
    assert call.failed


def test_violation_first_seen_in_teardown_fails_the_teardown():
    item = _item()
    with _running(item):
        call = _published_report(item, "call")
        _connect_to_test_db()
        teardown = _published_report(item, "teardown")
    assert call.passed
    assert teardown.failed
    assert GUARD_MESSAGE in str(teardown.longrepr)


# Connection attempts: seen before the DBAPI connect, so a failed one counts too.


def _attempt_on(database: str) -> None:
    guard._check_test_database_connect_attempt(None, None, [], {"database": database})


async def test_failed_connection_attempt_to_test_db_is_flagged():
    # Nothing listens on port 1: the connect fails, as it does before this worker's
    # database exists, and engine_connect never fires.
    engine = create_async_engine(
        f"postgresql+asyncpg://127.0.0.1:1/{get_test_db_name()}",
        poolclass=NullPool,
    )
    item = _item()
    try:
        with _running(item), pytest.raises(OSError):
            async with engine.connect():
                pass
    finally:
        await engine.dispose()
    assert _flagged(item)


def test_attempt_on_another_database_is_not_flagged():
    item = _item()
    with _running(item):
        _attempt_on("postgres")
    assert not _flagged(item)


def test_attempt_then_connection_fails_the_test_once():
    item = _item()
    with _running(item):
        _attempt_on(get_test_db_name())
        _connect_to_test_db()
        call = _published_report(item, "call")
        teardown = _published_report(item, "teardown")
    assert call.failed
    assert teardown.passed


def test_attempt_listener_is_registered_on_every_engine():
    assert event.contains(Engine, "do_connect", guard._check_test_database_connect_attempt)


def test_guard_hooks_run_in_the_real_test_run(request):
    # Importing the module, as this file does, registers its listeners but not its
    # hook wrappers: only the pytest_plugins entry in api/conftest.py does that.
    assert request.config.pluginmanager.is_registered(guard)
    assert guard._running_test[0] is request.node
