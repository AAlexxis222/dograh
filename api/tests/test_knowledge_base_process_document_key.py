from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI

from api.routes import knowledge_base
from api.services.auth.depends import get_user

USER = SimpleNamespace(id=1, provider_id="p1", selected_organization_id=7)


@pytest.fixture
async def process_api():
    app = FastAPI()
    app.include_router(knowledge_base.router)
    app.dependency_overrides[get_user] = lambda: USER
    now = datetime(2026, 12, 15)
    create_document = AsyncMock(
        return_value=SimpleNamespace(id=3, created_at=now, updated_at=now)
    )
    enqueue = AsyncMock()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        with (
            patch.object(
                knowledge_base,
                "db_client",
                SimpleNamespace(create_document=create_document),
            ),
            patch.object(knowledge_base, "enqueue_document_processing", enqueue),
            patch.object(knowledge_base, "capture_event", MagicMock()),
        ):
            yield SimpleNamespace(
                http=http, create_document=create_document, enqueue=enqueue
            )


async def _process(api, s3_key: str):
    return await api.http.post(
        "/knowledge-base/process-document",
        json={"document_uuid": "d1", "s3_key": s3_key},
    )


async def test_process_document_rejects_a_key_of_another_org(process_api):
    response = await _process(process_api, "knowledge_base/9/d1/menu.txt")

    assert response.status_code == 403
    process_api.create_document.assert_not_awaited()
    process_api.enqueue.assert_not_awaited()


async def test_process_document_accepts_a_key_of_the_own_org(process_api):
    response = await _process(process_api, "knowledge_base/7/d1/menu.txt")

    assert response.status_code == 200
    process_api.enqueue.assert_awaited_once()
