"""A presigned storage URL is a credential: a failed CSV download never logs or returns it (VOZ-N0-47)."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from loguru import logger

from api.services.campaign.sources.csv import CSVSyncService

SECRET = "X-Amz-Signature=0123456789abcdef"
SIGNED = f"http://minio:9000/voice-audio/campaigns/7/contacts.csv?X-Amz-Expires=3600&{SECRET}"
_REQUEST = httpx.Request("GET", SIGNED)


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError(f"connection refused for {SIGNED}", request=_REQUEST),
        httpx.HTTPStatusError(
            f"Client error '403 Forbidden' for url '{SIGNED}'",
            request=_REQUEST,
            response=httpx.Response(403, request=_REQUEST),
        ),
    ],
    ids=["unreachable", "refused"],
)
async def test_a_failed_csv_download_never_logs_or_returns_the_presigned_url(failure):
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG", format="{message}")
    client = MagicMock()
    client.get = AsyncMock(side_effect=failure)
    session = MagicMock()
    session.__aenter__ = AsyncMock(return_value=client)
    session.__aexit__ = AsyncMock(return_value=False)
    try:
        with (
            patch("api.services.campaign.sources.csv.storage_fs") as storage,
            patch(
                "api.services.campaign.sources.csv.httpx.AsyncClient",
                return_value=session,
            ),
        ):
            storage.aget_signed_url = AsyncMock(return_value=SIGNED)
            with pytest.raises(ValueError) as raised:
                await CSVSyncService()._fetch_csv_data("campaigns/7/contacts.csv")
    finally:
        logger.remove(sink)
    assert SECRET not in "\n".join(lines)
    assert SECRET not in str(raised.value)
    assert (
        raised.value.__suppress_context__
    )  # raised "from None": the httpx error is not chained
    assert any("campaigns/7/contacts.csv" in line for line in lines)
