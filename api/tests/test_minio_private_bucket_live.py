"""Against a real MinIO: an upgraded bucket loses the anonymous policy and only presigned URLs
open it (VOZ-N0-47, e40218488bd3).

GATED (VOZ-AC-B9-36): runs only with MINIO_LIVE_ENDPOINT, the host:port of a throwaway MinIO whose
root user is minioadmin/minioadmin; otherwise it is skipped with code minio_missing."""

import io
import json
import os
import uuid
from urllib.parse import urlsplit

import httpx
import pytest
from minio import Minio
from minio.error import S3Error

from api.services.filesystem.minio import MinioFileSystem
from api.tests.test_direct_uploads import BACKENDS, UPLOADS, s3_storage, use_storage

ENDPOINT = os.getenv("MINIO_LIVE_ENDPOINT", "")
pytestmark = pytest.mark.skipif(
    not ENDPOINT,
    reason="GATED minio_missing: set MINIO_LIVE_ENDPOINT to a throwaway MinIO (minioadmin/minioadmin)",
)
BODY = b"RIFF-n047"


def _previous_anonymous_policy(bucket: str) -> str:
    """The policy every start of the previous version set (minio.py before VOZ-N0-47)."""
    return json.dumps(
        {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": "*"},
                    "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                    "Resource": [f"arn:aws:s3:::{bucket}/*"],
                },
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": "*"},
                    "Action": ["s3:ListBucket"],
                    "Resource": [f"arn:aws:s3:::{bucket}"],
                },
            ],
        }
    )


@pytest.fixture
def upgraded_bucket():
    admin = Minio(
        ENDPOINT, access_key="minioadmin", secret_key="minioadmin", secure=False
    )
    name = f"n047-{uuid.uuid4().hex[:12]}"
    admin.make_bucket(name)
    admin.set_bucket_policy(name, _previous_anonymous_policy(name))
    admin.put_object(name, "recordings/1.wav", io.BytesIO(BODY), len(BODY))
    yield admin, name
    for item in admin.list_objects(name, recursive=True):
        admin.remove_object(name, item.object_name)
    admin.remove_bucket(name)


async def test_an_upgraded_bucket_is_private_and_presigned_urls_open_it(
    upgraded_bucket,
):
    admin, name = upgraded_bucket
    fs = MinioFileSystem(
        endpoint=ENDPOINT, bucket_name=name, public_endpoint=f"http://{ENDPOINT}"
    )
    base = f"http://{ENDPOINT}/{name}"
    async with httpx.AsyncClient() as http:
        assert (await http.get(f"{base}/recordings/1.wav")).status_code == 403
        assert (await http.get(f"{base}?list-type=2")).status_code == 403
        assert (await http.put(f"{base}/x.csv", content=b"a,b")).status_code == 403
        assert (await http.delete(f"{base}/recordings/1.wav")).status_code == 403

        signed = await fs.aget_signed_url("recordings/1.wav", expiration=60)
        opened = await http.get(signed)
        assert (opened.status_code, opened.content) == (200, BODY)
        stretched = signed.replace("X-Amz-Expires=60", "X-Amz-Expires=3600")
        assert (await http.get(stretched)).status_code == 403

        internal = await fs.aget_signed_url(
            "recordings/1.wav", expiration=60, use_internal_endpoint=True
        )
        assert (await http.get(internal)).status_code == 200

        contacts = f"campaigns/1/{uuid.uuid4().hex}.csv"
        form = await fs.aget_presigned_post(
            file_path=contacts, content_type="text/csv", max_size=3, expiration=60
        )
        posted = await http.post(
            form["url"], data=form["fields"], files={"file": ("contacts.csv", b"a,b")}
        )
        assert posted.status_code == 204
    assert admin.stat_object(name, contacts).size == 3


def _backend_under_test(backend: str, admin: Minio, bucket: str, monkeypatch):
    if backend == "minio":
        return MinioFileSystem(
            endpoint=ENDPOINT,
            bucket_name=bucket,
            public_endpoint=f"http://{ENDPOINT}",
        )
    # The S3 backend reads its credentials where boto looks for them: those of the MinIO root.
    root = admin._provider.retrieve()
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", root.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", root.secret_key)
    return s3_storage(
        bucket, backend, endpoint_url=f"http://{ENDPOINT}", addressing_style="path"
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("upload_name", UPLOADS)
async def test_the_storage_server_refuses_a_file_above_the_limit(
    upgraded_bucket, monkeypatch, backend, upload_name
):
    admin, bucket = upgraded_bucket
    use_storage(monkeypatch, _backend_under_test(backend, admin, bucket, monkeypatch))
    upload = UPLOADS[upload_name]
    form, object_name = await upload.route(upload.limit)

    async with httpx.AsyncClient(timeout=60) as http:

        async def post(size: int, **changed: str) -> httpx.Response:
            return await http.post(
                form.upload_url,
                data={**form.upload_fields, **changed},
                files={"file": ("upload", b"a" * size, upload.content_type)},
            )

        above = await post(upload.limit + 1)
        assert (above.status_code, "EntityTooLarge" in above.text) == (400, True)
        elsewhere = {"key": f"{object_name}.other"}
        assert (await post(1, **elsewhere)).status_code == 403
        assert (await post(1, **{"Content-Type": "text/html"})).status_code == 403
        with pytest.raises(S3Error):
            admin.stat_object(bucket, object_name)

        assert (await post(upload.limit)).status_code == 204
    assert admin.stat_object(bucket, object_name).size == upload.limit


async def test_a_presigned_url_opens_only_for_the_host_it_was_signed_for(
    upgraded_bucket,
):
    # The proxy in front of MinIO must pass the browser's Host through unchanged.
    _, name = upgraded_bucket
    port = ENDPOINT.rsplit(":", 1)[1]
    fs = MinioFileSystem(
        endpoint=ENDPOINT,
        bucket_name=name,
        public_endpoint=f"http://public.example:{port}",
    )
    signed = urlsplit(await fs.aget_signed_url("recordings/1.wav", expiration=60))
    target = f"http://{ENDPOINT}{signed.path}?{signed.query}"
    async with httpx.AsyncClient() as http:
        kept = await http.get(target, headers={"Host": f"public.example:{port}"})
        rewritten = await http.get(target)
    assert kept.status_code == 200
    assert rewritten.status_code == 403
