"""Per-worker Postgres and Redis URLs (api/tests/db_urls.py) and the `-n auto` cap in api/conftest.py.

Each worker URL is read back the way its consumer reads it: the Postgres one with
get_test_db_name, the Redis one with redis-py's own URL parser, which is what the
application's Redis clients use, so the tests check the database they really get.
"""

from urllib.parse import urlparse

import pytest
import redis

from api.constants import APP_ROOT_DIR
from api.tests.db_urls import (
    database_url_for_worker,
    get_test_db_name,
    redis_url_for_worker,
    redis_workers_that_fit,
)


@pytest.mark.parametrize(
    "url, worker, worker_url",
    [
        (
            "postgresql+asyncpg://localhost:5432/test_db",
            "gw0",
            "postgresql+asyncpg://localhost:5432/test_db_gw0",
        ),
        (
            "postgresql+asyncpg://user@db:5432/test_db?ssl=disable",
            "gw3",
            "postgresql+asyncpg://user@db:5432/test_db_gw3?ssl=disable",
        ),
    ],
)
def test_worker_database_is_the_test_database_suffixed_with_the_worker(
    monkeypatch, url, worker, worker_url
):
    assert database_url_for_worker(url, worker) == worker_url
    monkeypatch.setenv("DATABASE_URL", worker_url)
    assert get_test_db_name() == f"test_db_{worker}"


def _database(url: str) -> int:
    return redis.Redis.from_url(url).connection_pool.connection_kwargs["db"]


@pytest.mark.parametrize("worker", [0, 1, 2, 3])
def test_workers_take_the_databases_after_the_configured_one(worker):
    assert _database(redis_url_for_worker("redis://localhost:6379/0", worker)) == worker + 1


@pytest.mark.parametrize(
    "url",
    [
        "redis://localhost:6379?db=3",
        "redis://localhost:6379/3?db=3",
        "redis://localhost:6379/0?db=3",
    ],
)
def test_database_chosen_by_query_is_moved_in_query_and_path(url):
    worker_url = redis_url_for_worker(url, 0)
    assert _database(worker_url) == 4
    assert urlparse(worker_url).path == "/4"


@pytest.mark.parametrize(
    "url",
    ["redis://localhost:6379", "redis://localhost:6379/", "redis://localhost:6379/0/", "redis://localhost:6379/x"],
)
def test_path_is_read_the_way_redis_py_reads_it(url):
    # redis-py leaves "db" unset (database 0) for these, so the first worker takes database 1.
    assert _database(redis_url_for_worker(url, 0)) == 1


def test_other_query_parameters_and_credentials_survive():
    worker_url = redis_url_for_worker(
        "redis://:p%40ss@localhost:6379?db=3&health_check_interval=5", 1
    )
    kwargs = redis.Redis.from_url(worker_url).connection_pool.connection_kwargs
    assert (kwargs["db"], kwargs["password"], kwargs["health_check_interval"]) == (5, "p@ss", 5)


def test_unix_socket_url_fails_with_a_clear_message():
    with pytest.raises(RuntimeError, match="unix socket"):
        redis_url_for_worker("unix:///tmp/redis.sock?db=0", 0)


@pytest.mark.parametrize(
    "url, fit",
    [
        ("redis://localhost:6379/0", 15),
        ("redis://localhost:6379", 15),
        ("redis://localhost:6379/12", 3),
        ("redis://localhost:6379?db=12", 3),
        ("redis://localhost:6379/15", 0),
    ],
)
def test_workers_that_fit_count_the_databases_above_the_configured_one(url, fit):
    assert redis_workers_that_fit(url) == fit


def test_worker_past_the_last_database_names_the_cap_and_the_ways_out():
    ways_out = r"3 workers fit\. Run with -n 3 or point REDIS_URL at a lower database"
    with pytest.raises(RuntimeError, match=ways_out):
        redis_url_for_worker("redis://localhost:6379/12", 3)


def _root_conftest(config):
    conftest = str(APP_ROOT_DIR / "conftest.py")
    plugins = config.pluginmanager.get_plugins()
    return next(p for p in plugins if getattr(p, "__file__", None) == conftest)


@pytest.mark.parametrize(
    "default, redis_url, workers",
    [
        (4, "redis://localhost:6379/0", 4),  # CI: 4 vCPUs, base database 0
        (32, "redis://localhost:6379/0", 15),
        (16, "redis://localhost:6379/12", 3),
    ],
)
def test_auto_worker_count_is_capped_by_the_free_redis_databases(
    pytestconfig, monkeypatch, default, redis_url, workers
):
    monkeypatch.setenv("REDIS_URL", redis_url)
    hook = _root_conftest(pytestconfig).pytest_xdist_auto_num_workers(pytestconfig)
    next(hook)
    with pytest.raises(StopIteration) as done:
        hook.send(default)
    assert done.value.value == workers
