"""A test reaches the test database only through the fixture that creates it.

`setup_test_database` creates and migrates the database once per session (per xdist
worker). A test that uses it without requesting that fixture works only when an
earlier test on the same worker happened to create it: an order dependency that
parallel and reordered runs expose. Every SQLAlchemy connection to the test database
(pooled ones included) is checked against the running test's fixture closure, and a
test that connects without the fixture fails, naming the code that connected.

A pytest plugin, registered by `pytest_plugins` in api/conftest.py.
"""

import traceback
from pathlib import Path

import greenlet
import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from api.tests.db_urls import get_test_db_name

_running_test: list[pytest.Item | None] = [None]
_db_without_fixture = pytest.StashKey[str]()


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
            path = Path(frame.filename).as_posix()
            if "/api/" in path and "/api/tests/" not in path and not path.endswith("/conftest.py"):
                return f"{path}:{frame.lineno} in {frame.name}"
    return "unknown caller"


@event.listens_for(Engine, "engine_connect")
def _check_test_database_dependency(connection) -> None:
    item = _running_test[0]
    if (
        item is not None
        and connection.engine.url.database == get_test_db_name()
        and "setup_test_database" not in item.fixturenames
        and _db_without_fixture not in item.stash
    ):
        item.stash[_db_without_fixture] = _first_app_frame()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _running_test[0] = item
    try:
        return (yield)
    finally:
        _running_test[0] = None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    caller = item.stash.get(_db_without_fixture, None)
    if caller and report.passed and call.when in ("call", "teardown"):
        report.outcome = "failed"
        report.longrepr = (
            f"connected to the test database without the setup_test_database fixture "
            f"(from {caller}); request a database fixture (db_session, test_engine, "
            f"setup_test_database) or stub the read"
        )
        item.stash[_db_without_fixture] = ""  # reported once
    return report
