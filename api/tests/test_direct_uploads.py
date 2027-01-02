"""Every direct browser-to-storage upload is a signed POST form, so the storage server itself refuses a file
above its limit.

The tests sign for real with both SDKs; only the MinIO constructor's network calls are replaced. That a
server enforces the signed policy is in test_minio_private_bucket_live.py."""

import base64
import json
import secrets
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from minio import Minio
from pydantic import ValidationError

from api.routes import knowledge_base, s3_signed_url, workflow, workflow_recording
from api.schemas.knowledge_base import DocumentUploadRequestSchema
from api.schemas.workflow_recording import BatchRecordingUploadRequestSchema
from api.services.filesystem.minio import MinioFileSystem
from api.services.filesystem.s3 import S3FileSystem

MIB = 1024 * 1024
USER = SimpleNamespace(id=1, selected_organization_id=7)
ROUTE_MODULES = (knowledge_base, s3_signed_url, workflow, workflow_recording)
# botocore's default signature ("s3") and SigV4 ("s3v4") sign their POST policies differently.
BACKENDS = ["minio", "s3", "s3v4"]


async def _document(size: int, filename: str = "guide.pdf"):
    # The document route takes no declared size: its form carries the limit itself.
    form = await knowledge_base.get_upload_url(
        DocumentUploadRequestSchema(filename=filename, mime_type="application/pdf"),
        USER,
    )
    return form, form.s3_key


async def _recording(size: int):
    batch = await workflow_recording.get_upload_urls(
        BatchRecordingUploadRequestSchema(
            files=[{"filename": "one.wav", "file_size": size}]
        ),
        USER,
    )
    return batch.items[0], batch.items[0].storage_key


async def _campaign_csv(size: int, content_type: str = "text/csv"):
    form = await s3_signed_url.get_presigned_upload_url(
        s3_signed_url.PresignedUploadUrlRequest(
            file_name="list.csv", file_size=size, content_type=content_type
        ),
        USER,
    )
    return form, form.file_key


async def _ambient_noise(size: int):
    form = await workflow.get_ambient_noise_upload_url(
        workflow.AmbientNoiseUploadRequest(
            workflow_id=4, filename="noise.wav", file_size=size
        ),
        USER,
    )
    return form, form.storage_key


class Upload(NamedTuple):
    route: object
    limit: int
    expires_in: int
    content_type: str


UPLOADS = {
    "document": Upload(_document, 5 * MIB, 1800, "application/pdf"),
    "recording": Upload(_recording, 5 * MIB, 1800, "audio/wav"),
    "campaign_csv": Upload(_campaign_csv, 10 * MIB, 900, "text/csv"),
    "ambient_noise": Upload(_ambient_noise, 10 * MIB, 1800, "audio/wav"),
}
DECLARED_SIZE = [name for name in UPLOADS if name != "document"]


def use_storage(monkeypatch, storage) -> None:
    """The four upload routes sign with ``storage``, with no database behind them."""
    for module in ROUTE_MODULES:
        monkeypatch.setattr(module, "storage_fs", storage)
    monkeypatch.setattr(
        workflow.db_client, "get_workflow", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(
        workflow_recording,
        "_generate_unique_recording_id",
        AsyncMock(return_value="clip1"),
    )


def s3_storage(bucket: str, backend: str, **kwargs) -> S3FileSystem:
    return S3FileSystem(
        bucket, signature_version="s3v4" if backend == "s3v4" else None, **kwargs
    )


@pytest.fixture(params=BACKENDS)
def storage(request, monkeypatch):
    if request.param == "minio":
        with (
            patch.object(Minio, "bucket_exists", return_value=True),
            patch.object(Minio, "delete_bucket_policy"),
        ):
            built = MinioFileSystem(
                bucket_name="uploads", public_endpoint="https://public.test"
            )
    else:
        # botocore signs with whatever its environment holds; nothing is sent anywhere.
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            monkeypatch.setenv(name, secrets.token_hex(16))
        built = s3_storage("uploads", request.param)
    use_storage(monkeypatch, built)
    return built


def _conditions(form) -> list:
    return json.loads(base64.b64decode(form.upload_fields["policy"]))["conditions"]


def _requires(conditions: list, name: str, value: str) -> bool:
    return {name: value} in conditions or ["eq", f"${name}", value] in conditions


@pytest.mark.parametrize("name", UPLOADS)
async def test_the_signed_form_caps_the_file_at_its_limit(storage, name):
    upload = UPLOADS[name]

    form, key = await upload.route(upload.limit)

    conditions = _conditions(form)
    assert ["content-length-range", 1, upload.limit] in conditions
    assert _requires(conditions, "key", key)
    assert _requires(conditions, "Content-Type", upload.content_type)
    assert _requires(conditions, "bucket", "uploads")
    assert form.upload_fields["key"] == key
    assert form.upload_fields["Content-Type"] == upload.content_type
    assert form.expires_in == upload.expires_in
    if isinstance(storage, MinioFileSystem):
        assert form.upload_url == "https://public.test/uploads/"


@pytest.mark.parametrize("name", DECLARED_SIZE)
async def test_the_signed_form_caps_the_file_at_the_declared_size(storage, name):
    form, _ = await UPLOADS[name].route(17)

    assert ["content-length-range", 1, 17] in _conditions(form)


@pytest.mark.parametrize("name", DECLARED_SIZE)
async def test_a_declared_size_above_the_limit_gets_no_form(name):
    with pytest.raises(ValidationError):
        await UPLOADS[name].route(UPLOADS[name].limit + 1)


@pytest.mark.parametrize(
    "request_form",
    [
        lambda: _document(1, filename="${filename}"),
        lambda: _campaign_csv(1, content_type="text/${filename}"),
    ],
    ids=["key", "content-type"],
)
async def test_a_value_storage_would_rewrite_gets_no_form(monkeypatch, request_form):
    # boto3 signs a key ending in ${filename} as a prefix: the form would open other names.
    sign = AsyncMock()
    use_storage(monkeypatch, SimpleNamespace(aget_presigned_post=sign))

    with pytest.raises(HTTPException) as refused:
        await request_form()

    assert refused.value.status_code == 400
    sign.assert_not_awaited()


@pytest.mark.parametrize("name", UPLOADS)
async def test_a_signing_failure_returns_no_url_and_no_detail(monkeypatch, name):
    sign = AsyncMock(side_effect=RuntimeError("internal cause"))
    use_storage(monkeypatch, SimpleNamespace(aget_presigned_post=sign))

    with pytest.raises(HTTPException) as failed:
        await UPLOADS[name].route(1)

    assert failed.value.status_code == 500
    assert "internal cause" not in failed.value.detail
