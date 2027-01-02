"""Sign the size-limited POST form of one direct browser-to-storage upload."""

from fastapi import HTTPException
from loguru import logger

from api.schemas.storage import UploadForm
from api.services.filesystem.base import BaseFileSystem
from api.services.upload_limits import UploadLimits


async def create_upload_form(
    storage: BaseFileSystem,
    *,
    key: str,
    content_type: str,
    limits: UploadLimits,
    file_size: int | None = None,
) -> UploadForm:
    """A form for exactly ``key``, whose file the storage server refuses above ``file_size``, or above
    the limit when the request declares no size (a declared one is validated against it at the route)."""
    # Storage substitutes form variables: boto3 signs a key ending in ${filename} as a prefix.
    if "${" in key or "${" in content_type:
        raise HTTPException(400, "Invalid upload file name or content type")
    try:
        post = await storage.aget_presigned_post(
            file_path=key,
            content_type=content_type,
            max_size=limits.max_bytes if file_size is None else file_size,
            expiration=limits.expires_in,
        )
    except Exception as exc:  # noqa: BLE001 - whatever the backend raises, no URL goes out
        logger.error(f"Could not sign an upload form: {type(exc).__name__}")
        raise HTTPException(500, "Failed to generate upload form") from None
    return UploadForm(
        upload_url=post["url"],
        upload_fields=post["fields"],
        expires_in=limits.expires_in,
    )
