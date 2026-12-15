from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from api.routes import s3_signed_url
from api.routes.s3_signed_url import (
    _extract_legacy_workflow_run_id,
    _extract_org_id_from_key,
)
from api.services import storage
from api.services.auth.depends import get_user


def test_split_recording_keys_are_workflow_run_artifacts_not_org_keys():
    assert _extract_legacy_workflow_run_id("recordings/1855/user.wav") == 1855
    assert _extract_legacy_workflow_run_id("recordings/1855/bot.wav") == 1855

    assert _extract_org_id_from_key("recordings/1855/user.wav") is None
    assert _extract_org_id_from_key("recordings/1855/bot.wav") is None


def test_legacy_recording_keys_do_not_fall_through_to_org_scoped_auth():
    assert _extract_legacy_workflow_run_id("recordings/1855.wav") == 1855
    assert _extract_legacy_workflow_run_id("recordings/1855/other.wav") is None

    assert _extract_org_id_from_key("recordings/1855.wav") is None
    assert _extract_org_id_from_key("recordings/1855/other.wav") is None
    assert _extract_org_id_from_key("recordings/1855/user.wav/nested") is None
    assert _extract_org_id_from_key("recordings/42/noveum/user/abc.wav") is None


def test_known_org_scoped_keys_extract_org_id():
    assert _extract_org_id_from_key("campaigns/42/source.csv") == 42
    assert _extract_org_id_from_key("knowledge_base/42/document/file.pdf") == 42
    assert _extract_org_id_from_key("recordings/42/greeting-123/greeting.wav") == 42
    assert _extract_legacy_workflow_run_id("campaigns/42/source.csv") is None


def test_unknown_numeric_prefix_is_not_treated_as_org_scoped():
    assert _extract_org_id_from_key("unknown/42/file.wav") is None


USER = SimpleNamespace(id=1, is_superuser=False, selected_organization_id=7)


@pytest.fixture
async def signing():
    """The route for a user of org 7 in an S3 deployment; every storage it builds is recorded."""
    app = FastAPI()
    app.include_router(s3_signed_url.router)
    app.dependency_overrides[get_user] = lambda: USER
    picked: list[str] = []

    def build(backend):
        picked.append(backend)
        return SimpleNamespace(
            aget_signed_url=AsyncMock(return_value=f"https://{backend}.example/signed")
        )

    current = SimpleNamespace(
        aget_signed_url=AsyncMock(return_value="https://current.example/signed")
    )
    db = SimpleNamespace(
        get_workflow_run=AsyncMock(return_value=None),
        get_recording_by_recording_id=AsyncMock(return_value=None),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        with (
            patch.object(storage, "get_storage_for_backend", build),
            patch.object(storage, "storage_fs", current),
            patch.object(s3_signed_url, "db_client", db),
            patch("api.constants.ENABLE_AWS_S3", True),
        ):
            yield SimpleNamespace(http=http, picked=picked, current=current, db=db)


async def test_a_requested_backend_cannot_override_the_runs(signing):
    signing.db.get_workflow_run.return_value = SimpleNamespace(
        id=5, storage_backend="s3"
    )
    resp = await signing.http.get(
        "/s3/signed-url",
        params={"key": "transcripts/5.txt", "storage_backend": "minio"},
    )
    assert resp.status_code == 400
    detail = resp.json()["detail"]
    assert detail["code"] == "storage_backend_mismatch"
    assert set(detail) == {"code", "where", "reason", "hint"}
    assert signing.picked == []


async def test_minio_is_never_built_on_request_in_an_s3_deployment(signing):
    # The cell case of 2b7215267cac: an org-scoped key with no record of its own.
    resp = await signing.http.get(
        "/s3/signed-url",
        params={"key": "campaigns/7/contacts.csv", "storage_backend": "minio"},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "storage_backend_mismatch"
    assert signing.picked == []


@pytest.mark.parametrize("requested", [None, "minio"], ids=["omitted", "agreeing"])
async def test_an_org_recording_is_signed_on_its_rows_backend(signing, requested):
    # "agreeing" is what the recordings UI sends: the row's own backend.
    signing.db.get_recording_by_recording_id.return_value = SimpleNamespace(
        storage_backend="minio"
    )
    params = {"key": "recordings/7/abc123/greeting.wav"}
    if requested:
        params["storage_backend"] = requested
    resp = await signing.http.get("/s3/signed-url", params=params)
    assert resp.status_code == 200
    assert signing.picked == ["minio"]
    signing.db.get_recording_by_recording_id.assert_awaited_once_with("abc123", 7)


async def test_an_org_recording_without_a_row_is_signed_on_the_current_backend(signing):
    resp = await signing.http.get(
        "/s3/signed-url", params={"key": "recordings/7/abc123/greeting.wav"}
    )
    assert resp.status_code == 200
    assert resp.json()["url"] == "https://current.example/signed"
    assert signing.picked == []


async def test_an_org_recording_row_refuses_a_request_for_another_backend(signing):
    signing.db.get_recording_by_recording_id.return_value = SimpleNamespace(
        storage_backend="s3"
    )
    resp = await signing.http.get(
        "/s3/signed-url",
        params={"key": "recordings/7/abc123/greeting.wav", "storage_backend": "minio"},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "storage_backend_mismatch"
    assert signing.picked == []


async def test_a_run_on_the_current_backend_uses_the_shared_storage(signing):
    signing.db.get_workflow_run.return_value = SimpleNamespace(
        id=5, storage_backend="s3"
    )
    resp = await signing.http.get("/s3/signed-url", params={"key": "transcripts/5.txt"})
    assert resp.status_code == 200
    assert resp.json()["url"] == "https://current.example/signed"
    assert signing.picked == []


async def test_a_backend_that_cannot_be_built_gives_a_handled_500(signing):
    # e.g. minio-py refusing a bucket-style AWS host as MINIO_PUBLIC_ENDPOINT.
    signing.db.get_workflow_run.return_value = SimpleNamespace(
        id=5, storage_backend="minio"
    )
    refused = ValueError("invalid Amazon AWS host dograh-voice-audio.s3.amazonaws.com")
    with patch.object(s3_signed_url, "storage_for", side_effect=refused):
        resp = await signing.http.get(
            "/s3/signed-url", params={"key": "transcripts/5.txt"}
        )
    assert resp.status_code == 500
    assert resp.json()["detail"] == "Failed to generate signed URL"


@pytest.mark.parametrize(
    "asked, granted",
    [(604800, 3600), (3601, 3600), (600, 600), (0, 1), (-30, 1)],
    ids=["a-week", "just-over", "within", "zero", "negative"],
)
async def test_expires_in_is_capped_like_the_public_link(signing, asked, granted):
    # "within" is a regression case.
    signing.db.get_workflow_run.return_value = SimpleNamespace(
        id=5, storage_backend="s3"
    )
    resp = await signing.http.get(
        "/s3/signed-url", params={"key": "transcripts/5.txt", "expires_in": asked}
    )
    assert resp.status_code == 200
    assert resp.json()["expires_in"] == granted
    assert signing.current.aget_signed_url.await_args.kwargs["expiration"] == granted


def test_the_signed_url_and_the_public_link_share_one_cap():
    from api.routes import public_download
    from api.services.runtime import durations

    assert durations.SIGNED_URL_MAX_S == 3600
    assert public_download.SIGNED_URL_MAX_S is durations.SIGNED_URL_MAX_S
    assert s3_signed_url.SIGNED_URL_MAX_S is durations.SIGNED_URL_MAX_S
    assert not hasattr(public_download, "_SIGNED_URL_MAX_S")
