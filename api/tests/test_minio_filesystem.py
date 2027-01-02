"""MinIO keeps its bucket private and hands out presigned URLs only (VOZ-N0-47, e40218488bd3).

Presigning is offline (the signers carry a fixed region), so these tests sign for real; only the
constructor's network calls are replaced."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from loguru import logger
from minio import Minio
from minio.error import S3Error

from api.services.filesystem import minio as minio_module
from api.services.filesystem.minio import MinioFileSystem

PUBLIC = "https://voice.example.com"


def _s3_error(code: str) -> S3Error:
    return S3Error(code, code, "/voice-audio", "request-id", "host-id", MagicMock())


@pytest.fixture
def minio_calls():
    with (
        patch.object(Minio, "bucket_exists", return_value=True) as bucket_exists,
        patch.object(Minio, "make_bucket") as make_bucket,
        patch.object(Minio, "set_bucket_policy") as set_policy,
        patch.object(Minio, "delete_bucket_policy") as delete_policy,
    ):
        yield SimpleNamespace(
            bucket_exists=bucket_exists,
            make_bucket=make_bucket,
            set_policy=set_policy,
            delete_policy=delete_policy,
        )


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    # The once-per-process warning keeps its memory in the module: every test starts clean.
    monkeypatch.setattr(
        minio_module, "_POLICY_NOT_CHECKED_WARNED", set(), raising=False
    )


@pytest.fixture
def errors():
    lines: list[str] = []
    sink = logger.add(lines.append, level="ERROR", format="{message}")
    yield lines
    logger.remove(sink)


@pytest.fixture
def warning_lines():
    lines: list[str] = []
    sink = logger.add(
        lines.append,
        level="WARNING",
        filter=lambda record: record["level"].name == "WARNING",
        format="{message}",
    )
    yield lines
    logger.remove(sink)


def _fs() -> MinioFileSystem:
    return MinioFileSystem(endpoint="minio:9000", public_endpoint=PUBLIC)


def test_start_never_sets_a_bucket_policy(minio_calls):
    _fs()
    minio_calls.set_policy.assert_not_called()


def test_start_removes_any_bucket_policy(minio_calls):
    _fs()
    minio_calls.delete_policy.assert_called_once_with("voice-audio")


def test_start_with_no_policy_left_logs_nothing(minio_calls, errors):
    # Regression: some MinIO versions answer a delete without a policy with this code.
    minio_calls.delete_policy.side_effect = _s3_error("NoSuchBucketPolicy")
    _fs()
    assert errors == []


@pytest.mark.parametrize(
    "failure",
    [_s3_error("InternalError"), OSError("connection refused")],
    ids=["server-error", "unreachable"],
)
def test_start_that_cannot_remove_the_policy_logs_it(minio_calls, errors, failure):
    minio_calls.delete_policy.side_effect = failure
    _fs()  # never raises: CI and the OpenAPI dump import the app with no MinIO running
    (line,) = errors
    assert "code=minio_bucket_policy_not_removed" in line
    assert "where=MinioFileSystem.__init__" in line
    assert "hint=" in line


@pytest.mark.parametrize("denied", ["bucket_exists", "delete_policy"])
def test_credentials_that_may_not_delete_policies_warn_once(
    minio_calls, errors, warning_lines, denied
):
    # A least-privilege external MinIO: no ERROR on every build, one WARNING per process.
    # Without s3:ListBucket the HEAD of bucket_exists is denied before the delete is tried.
    getattr(minio_calls, denied).side_effect = _s3_error("AccessDenied")
    _fs()
    _fs()
    (line,) = warning_lines
    assert "code=minio_bucket_policy_not_checked" in line
    assert "where=MinioFileSystem.__init__" in line
    assert "hint=" in line
    assert errors == []


def test_a_missing_bucket_is_created_before_its_policy_is_removed(minio_calls):
    minio_calls.bucket_exists.return_value = False
    order: list[str] = []
    minio_calls.make_bucket.side_effect = lambda name: order.append("make_bucket")
    minio_calls.delete_policy.side_effect = lambda name: order.append(
        "delete_bucket_policy"
    )
    _fs()
    minio_calls.make_bucket.assert_called_once_with("voice-audio")
    assert order == ["make_bucket", "delete_bucket_policy"]


@pytest.mark.parametrize("code", ["BucketAlreadyOwnedByYou", "BucketAlreadyExists"])
def test_a_bucket_created_meanwhile_counts_as_present(minio_calls, errors, code):
    # Several roles start at once: another process created the bucket after bucket_exists.
    minio_calls.bucket_exists.return_value = False
    minio_calls.make_bucket.side_effect = _s3_error(code)
    _fs()
    minio_calls.delete_policy.assert_called_once_with("voice-audio")
    assert errors == []


async def test_signed_url_is_presigned_for_the_public_origin(minio_calls):
    url = await _fs().aget_signed_url("recordings/42.wav", expiration=600)
    parts = urlsplit(url)
    query = parse_qs(parts.query)
    assert (parts.scheme, parts.netloc, parts.path) == (
        "https",
        "voice.example.com",
        "/voice-audio/recordings/42.wav",
    )
    assert query["X-Amz-Expires"] == ["600"]
    assert query["X-Amz-SignedHeaders"] == ["host"]
    assert query["X-Amz-Credential"][0].endswith("/us-east-1/s3/aws4_request")
    assert query["X-Amz-Signature"][0]


async def test_internal_signed_url_is_presigned_for_the_internal_endpoint(minio_calls):
    url = await _fs().aget_signed_url(
        "campaigns/7/contacts.csv", expiration=3600, use_internal_endpoint=True
    )
    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc) == ("http", "minio:9000")
    assert parse_qs(parts.query)["X-Amz-Expires"] == ["3600"]


async def _upload_form(fs: MinioFileSystem):
    return await fs.aget_presigned_post(
        file_path="campaigns/7/contacts.csv",
        content_type="text/csv",
        max_size=10,
        expiration=900,
    )


async def test_upload_is_a_signed_post_to_the_public_bucket(minio_calls):
    fs = MinioFileSystem(
        endpoint="minio:9000", public_endpoint="https://Voice.Example.com"
    )
    form = await _upload_form(fs)
    assert form["url"] == "https://voice.example.com/voice-audio/"
    assert form["fields"]["x-amz-signature"]


async def test_urls_are_signed_for_the_configured_region(minio_calls):
    # A MinIO started with MINIO_SITE_REGION refuses URLs signed for any other region.
    fs = MinioFileSystem(
        endpoint="minio:9000", public_endpoint=PUBLIC, region="eu-west-1"
    )
    urls = [
        await fs.aget_signed_url("recordings/42.wav"),
        await fs.aget_signed_url("recordings/42.wav", use_internal_endpoint=True),
    ]
    credentials = [parse_qs(urlsplit(url).query)["X-Amz-Credential"][0] for url in urls]
    credentials.append((await _upload_form(fs))["fields"]["x-amz-credential"])
    for credential in credentials:
        assert credential.endswith("/eu-west-1/s3/aws4_request"), credential


async def test_urls_are_signed_for_the_lowercase_host_browsers_send(minio_calls):
    fs = MinioFileSystem(
        endpoint="minio:9000", public_endpoint="https://Voice.Example.com"
    )
    url = await fs.aget_signed_url("recordings/42.wav")
    assert urlsplit(url).netloc == "voice.example.com"


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://voice.example.com/storage",
        "https://voice.example.com/?x=1",
        "https://user:pw@voice.example.com",
        "https://@voice.example.com",
    ],
    ids=["path", "query", "userinfo", "empty-userinfo"],
)
def test_public_endpoint_must_be_an_origin(minio_calls, endpoint):
    with pytest.raises(ValueError, match="code=minio_public_endpoint_not_origin"):
        MinioFileSystem(endpoint="minio:9000", public_endpoint=endpoint)


def test_public_endpoint_with_a_trailing_slash_is_an_origin(minio_calls):
    # Regression: "https://host/" is how operators often write an origin.
    MinioFileSystem(endpoint="minio:9000", public_endpoint=PUBLIC + "/")
