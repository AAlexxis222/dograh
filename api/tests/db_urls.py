"""URLs of the test database, and of each pytest-xdist worker's Postgres and Redis databases.

api/conftest.py points DATABASE_URL at the pytest-xdist worker's own database
before any test code runs; reading it per call (never at import) keeps these
helpers on that database whenever they are imported.
"""

import os
from urllib.parse import parse_qs, parse_qsl, quote, unquote, urlencode, urlparse, urlunparse

REDIS_DATABASES = 16  # a stock Redis server has databases 0-15


def get_test_database_url() -> str:
    """Get the test database URL from the DATABASE_URL env var."""
    test_url = os.environ.get("DATABASE_URL")
    if not test_url:
        raise ValueError("DATABASE_URL environment variable is not set")
    return test_url


def get_base_database_url() -> str:
    """Get base database URL (postgres) for creating/dropping test database."""
    parsed = urlparse(get_test_database_url())
    return urlunparse(
        (
            parsed.scheme,
            parsed.netloc,
            "/postgres",
            parsed.params,
            parsed.query,
            parsed.fragment,
        )
    )


def get_test_db_name() -> str:
    """Extract the test database name from DATABASE_URL."""
    parsed = urlparse(get_test_database_url())
    return parsed.path.lstrip("/")


def database_url_for_worker(database_url: str, worker: str) -> str:
    """`database_url` moved to xdist worker `worker`'s own database, `<name>_<worker>`."""
    parsed = urlparse(database_url)
    return urlunparse(parsed._replace(path=f"{parsed.path}_{worker}"))


def _redis_database(redis_url: str) -> int:
    """The database index a Redis URL selects, read the way redis-py reads it."""
    parsed = urlparse(redis_url)
    if parsed.scheme == "unix":
        raise RuntimeError(
            "REDIS_URL points at a unix socket; per-worker Redis databases need a "
            "redis:// or rediss:// URL"
        )
    # redis-py takes ?db= over the path (redis.connection.parse_url).
    query_db = parse_qs(parsed.query).get("db")
    if query_db:
        return int(query_db[0])
    # Without ?db=, redis-py drops every "/" of the path and keeps database 0 when what is left is
    # not a number (redis 5.3.1, connection.py parse_url).
    try:
        return int(unquote(parsed.path).replace("/", ""))
    except ValueError:
        return 0


def redis_workers_that_fit(redis_url: str) -> int:
    """How many xdist workers get a Redis database of their own above REDIS_URL's."""
    return max(REDIS_DATABASES - 1 - _redis_database(redis_url), 0)


def redis_url_for_worker(redis_url: str, worker: int) -> str:
    """`redis_url` moved to xdist worker number `worker`'s own database.

    The configured database stays for serial runs; workers take the ones after it.
    """
    database = _redis_database(redis_url)
    fit = redis_workers_that_fit(redis_url)
    if worker >= fit:
        raise RuntimeError(
            f"no Redis database for xdist worker gw{worker}: with REDIS_URL on database "
            f"{database}, {fit} workers fit. Run with -n {fit} or point REDIS_URL at a "
            f"lower database."
        )
    index = str(database + 1 + worker)
    parsed = urlparse(redis_url)
    query = parsed.query
    if "db" in parse_qs(query, keep_blank_values=True):
        pairs = parse_qsl(query, keep_blank_values=True)
        query = urlencode([(k, index if k == "db" else v) for k, v in pairs], quote_via=quote)
    # The path and ?db= both name the worker's database, so neither keeps the old one.
    return urlunparse(parsed._replace(path=f"/{index}", query=query))
