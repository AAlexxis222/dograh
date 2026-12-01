"""URLs of the test database, read from DATABASE_URL on every call.

api/conftest.py points DATABASE_URL at the pytest-xdist worker's own database
before any test code runs; reading it per call (never at import) keeps these
helpers on that database whenever they are imported.
"""

import os
from urllib.parse import urlparse, urlunparse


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
