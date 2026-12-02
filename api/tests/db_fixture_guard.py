"""A test reaches the test database only through the fixture that creates it.

`setup_test_database` creates and migrates the database once per session (per xdist
worker). A test that uses it without requesting that fixture works only when an
earlier test on the same worker happened to create it: an order dependency that
parallel and reordered runs expose. Every SQLAlchemy connection attempt to the test
database (failed ones and pooled checkouts included) is checked against the running
test's fixture closure, and a test that connects without the fixture fails, naming
the code that connected.

Only code the running test started counts: a task left behind by an earlier test
belongs to that test and fails nobody.

A pytest plugin, registered by `pytest_plugins` in api/conftest.py.
"""

import traceback
from contextvars import ContextVar
from pathlib import Path

import greenlet
import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from api.constants import APP_ROOT_DIR
from api.tests.db_urls import get_test_db_name

_running_test: list[pytest.Item | None] = [None]
# The test whose code is executing. Every asyncio task copies it when it is created
# (pytest-asyncio runs each test and fixture in a copy of the current context), so a
# task keeps naming the test that started it after that test has ended.
_test_owning_code: ContextVar[pytest.Item] = ContextVar("test_owning_code")
_db_without_fixture = pytest.StashKey[str]()
_APP_TESTS_DIR = APP_ROOT_DIR / "tests"


def _is_app_code(filename: str) -> bool:
    path = Path(filename)
    if not path.is_absolute():  # "<frozen ...>", "<string>": not a file of ours
        return False
    path = path.resolve()
    return (
        path.is_relative_to(APP_ROOT_DIR)
        and not path.is_relative_to(_APP_TESTS_DIR)
        and path.name != "conftest.py"
    )


def _first_app_frame() -> str:
    """The innermost application (non-test) frame that led to the connection.

    SQLAlchemy's async layer runs the connect in a child greenlet; the awaiting
    application code is on the parent greenlet's stack.
    """
    stacks = [traceback.extract_stack()]
    parent = greenlet.getcurrent().parent
    if parent is not None and parent.gr_frame is not None:
        stacks.append(traceback.extract_stack(parent.gr_frame))
    for stack in stacks:
        for frame in reversed(stack):
            if _is_app_code(frame.filename):
                return f"{Path(frame.filename).as_posix()}:{frame.lineno} in {frame.name}"
    return "unknown caller"


def _test_that_started_this_code() -> pytest.Item | None:
    try:
        return _test_owning_code.get()
    except LookupError:  # a thread that did not copy the context (run_in_executor)
        return _running_test[0]


def _flag_running_test(database: str | None) -> None:
    item = _running_test[0]
    if (
        item is not None
        and "setup_test_database" not in item.fixturenames
        and database == get_test_db_name()
        and _db_without_fixture not in item.stash
        and _test_that_started_this_code() is item
    ):
        item.stash[_db_without_fixture] = _first_app_frame()


@event.listens_for(Engine, "engine_connect")
def _check_test_database_dependency(connection) -> None:
    _flag_running_test(connection.engine.url.database)


@event.listens_for(Engine, "do_connect")
def _check_test_database_connect_attempt(dialect, conn_rec, cargs, cparams) -> None:
    # Fires before the DBAPI connect: an attempt that fails because this worker's
    # database does not exist yet, and that the code under test swallows, still counts.
    _flag_running_test(cparams.get("database"))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    previous = _running_test[0]
    _running_test[0] = item
    owner = _test_owning_code.set(item)
    try:
        return (yield)
    finally:
        _test_owning_code.reset(owner)
        _running_test[0] = previous


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    caller = item.stash.get(_db_without_fixture, None)
    if not caller or (call.when == "setup" and report.passed):
        return report  # a violation during a passing setup goes on the call report
    if report.passed:
        report.outcome = "failed"
        report.longrepr = (
            f"connected to the test database without the setup_test_database fixture "
            f"(from {caller}); request a database fixture (db_session, test_engine, "
            f"setup_test_database) or stub the read"
        )
    # Reported once. A phase that did not pass already shows the test, so the
    # violation is dropped there rather than turning a later passing phase red.
    item.stash[_db_without_fixture] = ""
    return report
