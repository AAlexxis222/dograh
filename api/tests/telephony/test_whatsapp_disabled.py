"""WhatsApp voice is off in this deployment (VOZ-SYNC-R9).

The provider code stays in the tree but is not registered, so it is not listed,
its webhook is not mounted and ``provider: "whatsapp"`` does not validate. Its
two configuration lookups never query inside ``credentials``.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

import api.services.telephony.providers  # noqa: F401  (registers every spec)
from api.app import app
from api.db import db_client
from api.schemas.telephony_config import TelephonyConfigurationCreateRequest
from api.services.telephony import registry


def test_whatsapp_is_not_a_registered_provider():
    assert "whatsapp" not in [spec.name for spec in registry.all_specs()]


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_whatsapp_webhook_is_not_mounted(method):
    response = TestClient(app).request(
        method,
        "/api/v1/telephony/whatsapp/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "t", "hub.challenge": "1"},
    )

    assert response.status_code == 404


def test_a_whatsapp_configuration_does_not_validate():
    with pytest.raises(ValidationError) as error:
        TelephonyConfigurationCreateRequest.model_validate(
            {
                "name": "wa",
                "config": {
                    "provider": "whatsapp",
                    "access_token": "t",
                    "waba_id": "waba_1",
                    "app_secret": "s",
                },
            }
        )

    assert [e["type"] for e in error.value.errors()] == ["union_tag_invalid"]


def _session_returning(rows: list):
    """An ``async_session`` whose one query returns ``rows``."""
    result = MagicMock()
    result.scalars.return_value.all.return_value = rows
    session = AsyncMock()
    session.execute = AsyncMock(return_value=result)
    ctx = AsyncMock()
    ctx.__aenter__.return_value = session
    return session, patch.object(db_client, "async_session", return_value=ctx)


def _where(session: AsyncMock) -> str:
    """The filter of the one statement the session ran, with its literal values."""
    statement = session.execute.await_args.args[0]
    sql = str(
        statement.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    return sql.split("WHERE", 1)[1]


@pytest.mark.asyncio
async def test_the_account_lookup_filters_on_the_account_id_column():
    row = SimpleNamespace(id=1)
    session, patched = _session_returning([row])
    with patched:
        found = await db_client.list_active_whatsapp_configurations_by_waba_id("waba_1")

    assert found == [row]
    where = _where(session)
    assert "telephony_configurations.provider = 'whatsapp'" in where
    assert "telephony_configurations.account_id = 'waba_1'" in where
    assert "telephony_configurations.inactive IS false" in where
    assert "credentials" not in where


def _row(row_id: int, credentials):
    return SimpleNamespace(id=row_id, credentials=credentials)


# Rows the lookup has to step over: no token, a legacy double-encoded document,
# a token that is not text.
UNUSABLE_ROWS = [
    _row(1, {}),
    _row(2, '{"webhook_verify_token": "tok-b"}'),
    _row(3, {"webhook_verify_token": 123}),
]
STORED = [
    _row(4, {"webhook_verify_token": "tok-a"}),
    _row(5, {"webhook_verify_token": "tok-b"}),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token", "expected_id"),
    [
        ("tok-b", 5),
        ("tok-a", 4),
        ("tok-", None),
        ("", None),
        ("123", None),
        ("tok-" + chr(233), None),
    ],
)
async def test_the_verify_token_is_compared_in_python(token, expected_id):
    session, patched = _session_returning(UNUSABLE_ROWS + STORED)
    with patched:
        found = await db_client.get_whatsapp_configuration_by_verify_token(token)

    assert (found.id if found else None) == expected_id
    where = _where(session)
    assert "telephony_configurations.provider = 'whatsapp'" in where
    assert "telephony_configurations.inactive IS false" in where
    assert "credentials" not in where
