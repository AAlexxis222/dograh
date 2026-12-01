"""TEMPORARY trial probe (ci/audit): list tests that open a connection to the test
database without requesting the `setup_test_database` fixture, i.e. tests that only work
when another test on the same worker created the database first. Loaded with
`-p api.tests._db_probe`; writes db_probe_<worker>.txt in the working directory."""

import os
from pathlib import Path
from urllib.parse import urlparse

import asyncpg
import asyncpg.connection
import pytest

_current: list = [None]
_hits: set[str] = set()


def _test_db_name() -> str:
    return urlparse(os.environ.get("DATABASE_URL", "")).path.lstrip("/")


def _wrap(connect):
    async def probe(*args, **kwargs):
        item = _current[0]
        database = kwargs.get("database") or urlparse(str(args[0]) if args else "").path.lstrip("/")
        if item is not None and database == _test_db_name() and "setup_test_database" not in item.fixturenames:
            _hits.add(item.nodeid)
        return await connect(*args, **kwargs)

    return probe


asyncpg.connect = _wrap(asyncpg.connect)
asyncpg.connection.connect = _wrap(asyncpg.connection.connect)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    _current[0] = item
    try:
        return (yield)
    finally:
        _current[0] = None


def pytest_sessionfinish(session):
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    Path(f"db_probe_{worker}.txt").write_text("".join(f"{n}\n" for n in sorted(_hits)))
