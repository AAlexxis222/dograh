from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from api.routes import workflow_recording
from api.services.auth.depends import get_user
from api.services.pipecat import recording_audio_cache
from api.utils.storage_keys import is_org_recording_key

USER = SimpleNamespace(id=1, is_superuser=False, selected_organization_id=7)


def _recording(storage_key: str, recording_id: str = "x1") -> dict:
    return {
        "recording_id": recording_id,
        "transcript": "hello",
        "storage_key": storage_key,
    }


@pytest.fixture
async def recordings_api():
    app = FastAPI()
    app.include_router(workflow_recording.router)
    app.dependency_overrides[get_user] = lambda: USER
    create = AsyncMock(
        side_effect=lambda **kw: SimpleNamespace(
            id=1,
            workflow_id=None,
            tts_provider=None,
            tts_model=None,
            tts_voice_id=None,
            recording_metadata=None,
            created_by=USER.id,
            created_at="2026-12-15T00:00:00Z",
            is_active=True,
            storage_backend="s3",
            **{k: kw[k] for k in ("recording_id", "organization_id", "transcript")},
            storage_key=kw["storage_key"],
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        with patch.object(
            workflow_recording, "db_client", SimpleNamespace(create_recording=create)
        ):
            yield SimpleNamespace(http=http, create=create)


async def test_create_rejects_a_key_of_another_org(recordings_api):
    response = await recordings_api.http.post(
        "/workflow-recordings/",
        json={"recordings": [_recording("recordings/9/x1/a.wav")]},
    )

    assert response.status_code == 403
    recordings_api.create.assert_not_awaited()


async def test_create_checks_every_item_before_creating_any(recordings_api):
    response = await recordings_api.http.post(
        "/workflow-recordings/",
        json={
            "recordings": [
                _recording("recordings/7/x1/a.wav"),
                _recording("recordings/9/x2/b.wav", "x2"),
            ]
        },
    )

    assert response.status_code == 403
    recordings_api.create.assert_not_awaited()


async def test_create_accepts_a_key_of_the_own_org(recordings_api):
    response = await recordings_api.http.post(
        "/workflow-recordings/",
        json={"recordings": [_recording("recordings/7/x1/a.wav")]},
    )

    assert response.status_code == 200
    recordings_api.create.assert_awaited_once()


async def test_upload_url_key_is_accepted_by_the_shared_pattern(recordings_api):
    sign = AsyncMock(return_value={"url": "https://upload.example/", "fields": {}})
    with (
        patch.object(
            workflow_recording,
            "_generate_unique_recording_id",
            AsyncMock(return_value="abc12345"),
        ),
        patch.object(
            workflow_recording,
            "storage_fs",
            SimpleNamespace(aget_presigned_post=sign),
        ),
    ):
        response = await recordings_api.http.post(
            "/workflow-recordings/upload-url",
            json={"files": [{"filename": "a/b.wav", "file_size": 10}]},
        )

    assert response.status_code == 200
    key = response.json()["items"][0]["storage_key"]
    assert is_org_recording_key(key, 7)


@pytest.mark.parametrize(
    "filename", ["", ".", "..", "..."], ids=["empty", "dot", "dotdot", "dots"]
)
async def test_upload_url_gives_a_name_without_one_a_fallback(recordings_api, filename):
    with (
        patch.object(
            workflow_recording,
            "_generate_unique_recording_id",
            AsyncMock(return_value="abc12345"),
        ),
        patch.object(
            workflow_recording,
            "storage_fs",
            SimpleNamespace(
                aget_presigned_post=AsyncMock(
                    return_value={"url": "https://upload/", "fields": {}}
                )
            ),
        ),
    ):
        response = await recordings_api.http.post(
            "/workflow-recordings/upload-url",
            json={"files": [{"filename": filename, "file_size": 10}]},
        )

    assert response.status_code == 200
    key = response.json()["items"][0]["storage_key"]
    assert key == "recordings/7/abc12345/audio.wav"
    assert is_org_recording_key(key, 7)


async def test_download_skips_a_stored_key_of_another_org():
    recording = SimpleNamespace(
        storage_key="recordings/9/abc/x.wav",
        storage_backend="s3",
        organization_id=5,
        recording_id="abc",
    )
    download = AsyncMock()

    with patch.object(recording_audio_cache, "download_storage_file", download):
        result = await recording_audio_cache._download_and_convert(
            recording, 16000, lambda backend: None
        )

    assert result is None
    download.assert_not_awaited()
