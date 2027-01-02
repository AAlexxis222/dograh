import asyncio
import io
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

from loguru import logger
from minio import Minio
from minio.datatypes import PostPolicy
from minio.error import S3Error

from .base import AsyncReadable, BaseFileSystem, PresignedPost

# Buckets whose policy this process may not delete (AccessDenied): each one is warned about once.
_POLICY_NOT_CHECKED_WARNED: set[str] = set()


class MinioFileSystem(BaseFileSystem):
    """MinIO implementation of the filesystem interface for OSS users.

    The bucket is private: it carries no bucket policy, every URL handed out is
    presigned for the host that will send it, and uploads are signed POST forms.
    - endpoint (host:port) + secure (bool): the SDK's container-to-container address,
      also used to sign URLs for internal callers.
    - public_endpoint (an origin, e.g. "https://example.com"): the address browsers use.
      The proxy in front of MinIO must pass that Host header through unchanged, or the
      signature does not match.
    """

    def __init__(
        self,
        endpoint: str = "localhost:9000",
        access_key: str = "minioadmin",
        secret_key: str = "minioadmin",
        bucket_name: str = "voice-audio",
        secure: bool = False,
        public_endpoint: Optional[str] = None,
        region: str = "us-east-1",
    ):
        if not public_endpoint:
            raise ValueError(
                "MinioFileSystem requires public_endpoint (set MINIO_PUBLIC_ENDPOINT). "
                "Expected a full URL with scheme, e.g. 'http://localhost:9000' or 'https://example.com'."
            )
        if not (
            public_endpoint.startswith("http://")
            or public_endpoint.startswith("https://")
        ):
            raise ValueError(
                f"MINIO_PUBLIC_ENDPOINT must include a scheme (http:// or https://), got: {public_endpoint!r}"
            )

        public = urlsplit(public_endpoint)
        if (
            public.path.strip("/")
            or public.query
            or public.fragment
            or public.username is not None
            or public.password is not None
        ):
            raise ValueError(
                "code=minio_public_endpoint_not_origin where=MinioFileSystem.__init__ "
                f"reason=MINIO_PUBLIC_ENDPOINT {public_endpoint!r} has a path, query, fragment "
                "or userinfo, and URLs are signed for scheme://host[:port] only "
                "hint=set MINIO_PUBLIC_ENDPOINT to the origin browsers use; the proxy serves the "
                "bucket at /<bucket>/ on that origin"
            )

        self.bucket_name = bucket_name
        self._public_origin = f"{public.scheme}://{public.netloc.lower()}"
        # Client for internal operations (uploads, etc.)
        self.client = Minio(
            endpoint, access_key=access_key, secret_key=secret_key, secure=secure
        )
        # Signers only: with the region given (the server's MINIO_SITE_REGION, MinIO's default
        # us-east-1), presigning makes no request for the bucket's location.
        # The signature covers the host as written, and browsers send it lowercase.
        self._public_signer = Minio(
            public.netloc.lower(),
            access_key=access_key,
            secret_key=secret_key,
            secure=public.scheme == "https",
            region=region,
        )
        self._internal_signer = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
            region=region,
        )
        self._make_private()

    def _make_private(self) -> None:
        """Create the bucket if missing and remove any bucket policy.

        Older versions set an anonymous read/write/list policy on every start; removing it
        here closes an upgraded deployment without a manual step. Never raises: no URL
        depends on a policy, and an unreachable MinIO (CI, a slow start) must not stop the API.
        """
        try:
            self._ensure_bucket()
            self.client.delete_bucket_policy(self.bucket_name)
        except Exception as e:
            code = e.code if isinstance(e, S3Error) else None
            if code == "NoSuchBucketPolicy":
                # Some MinIO versions answer a delete without a policy with this code.
                return
            if code == "AccessDenied":
                # Least-privilege credentials: denied on the bucket check (no s3:ListBucket)
                # or on the policy removal.
                self._warn_policy_not_checked()
                return
            self._log_policy_not_removed(e)

    def _ensure_bucket(self) -> None:
        """Create the bucket if missing; one another process created meanwhile counts as present."""
        if self.client.bucket_exists(self.bucket_name):
            return
        try:
            self.client.make_bucket(self.bucket_name)
        except S3Error as e:
            if e.code not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                raise

    def _warn_policy_not_checked(self) -> None:
        """Credentials that may not check the bucket or delete its policy: once per process."""
        if self.bucket_name in _POLICY_NOT_CHECKED_WARNED:
            return
        _POLICY_NOT_CHECKED_WARNED.add(self.bucket_name)
        logger.warning(
            "code=minio_bucket_policy_not_checked where=MinioFileSystem.__init__ "
            "reason=MINIO_ACCESS_KEY may not check bucket {} or delete its policy "
            "(AccessDenied), so "
            "whether it still carries the anonymous policy of older versions is unknown "
            "hint=check it with 'mc anonymous get <alias>/{}' and remove it with "
            "'mc anonymous set none <alias>/{}'; this is written once per process",
            self.bucket_name,
            self.bucket_name,
            self.bucket_name,
        )

    def _log_policy_not_removed(self, error: Exception) -> None:
        logger.error(
            "code=minio_bucket_policy_not_removed where=MinioFileSystem.__init__ "
            "reason=could not confirm that bucket {} has no policy ({}) "
            "hint=check that MinIO is reachable and MINIO_ACCESS_KEY may delete bucket "
            "policies, or run 'mc anonymous set none <alias>/{}'; it is retried each "
            "time the MinIO storage is built",
            self.bucket_name,
            type(error).__name__,
            self.bucket_name,
        )

    async def acreate_file(self, file_path: str, content: AsyncReadable) -> bool:
        try:
            data = await content.read()

            def _put():
                # The MinIO SDK requires a stream with .read(), not raw bytes.
                self.client.put_object(
                    self.bucket_name,
                    file_path,
                    data=io.BytesIO(data),
                    length=len(data),
                )

            await asyncio.to_thread(_put)
            return True
        except S3Error:
            return False

    async def aupload_file(self, local_path: str, destination_path: str) -> bool:
        try:

            def _fput():
                self.client.fput_object(self.bucket_name, destination_path, local_path)

            await asyncio.to_thread(_fput)
            return True
        except S3Error:
            return False

    async def aget_signed_url(
        self,
        file_path: str,
        expiration: int = 3600,
        force_inline: bool = False,
        use_internal_endpoint: bool = False,
    ) -> Optional[str]:
        """Presigned GET URL. force_inline is not applied: the stored content type decides."""
        signer = self._internal_signer if use_internal_endpoint else self._public_signer
        try:
            return signer.presigned_get_object(
                self.bucket_name, file_path, expires=timedelta(seconds=expiration)
            )
        except Exception as e:
            logger.error(f"Error generating MinIO URL: {e}")
            return None

    async def aget_file_metadata(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Get MinIO object metadata."""
        try:

            def _stat():
                return self.client.stat_object(self.bucket_name, file_path)

            stat = await asyncio.to_thread(_stat)
            return {
                "size": stat.size,
                "created_at": stat.last_modified,
                "modified_at": stat.last_modified,
                "etag": stat.etag.strip('"') if stat.etag else None,
                "content_type": stat.content_type,
                "storage_class": None,  # MinIO doesn't have storage classes like S3
            }
        except S3Error:
            return None

    async def aget_presigned_post(
        self, *, file_path: str, content_type: str, max_size: int, expiration: int
    ) -> PresignedPost:
        policy = PostPolicy(
            self.bucket_name, datetime.now(UTC) + timedelta(seconds=expiration)
        )
        policy.add_equals_condition("key", file_path)
        policy.add_equals_condition("Content-Type", content_type)
        policy.add_content_length_range_condition(1, max_size)
        # The SDK returns the signature fields only: the form also carries the two exact values.
        signed = self._public_signer.presigned_post_policy(policy)
        return {
            "url": f"{self._public_origin}/{self.bucket_name}/",
            "fields": {**signed, "key": file_path, "Content-Type": content_type},
        }

    async def adownload_file(self, source_path: str, local_path: str) -> bool:
        """Download a file from MinIO to local path."""
        try:

            def _fget():
                self.client.fget_object(self.bucket_name, source_path, local_path)

            await asyncio.to_thread(_fget)
            return True
        except S3Error:
            return False

    async def acopy_file(self, source_path: str, destination_path: str) -> bool:
        """Copy a file within MinIO (server-side copy)."""
        try:
            from minio.commonconfig import CopySource

            def _copy():
                self.client.copy_object(
                    self.bucket_name,
                    destination_path,
                    CopySource(self.bucket_name, source_path),
                )

            await asyncio.to_thread(_copy)
            return True
        except S3Error:
            return False
