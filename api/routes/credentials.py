"""API routes for managing webhook credentials."""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from api.db import db_client
from api.db.models import UserModel
from api.enums import WebhookCredentialType
from api.sdk_expose import sdk_expose
from api.services.auth.depends import get_user
from api.services.security.credential_origin import (
    allowed_origin_of,
    normalized_origin,
    why_unsendable,
    with_allowed_origin,
)

router = APIRouter(prefix="/credentials")


# Request/Response schemas
class CreateCredentialRequest(BaseModel):
    """Request schema for creating a webhook credential."""

    name: str
    description: Optional[str] = None
    credential_type: WebhookCredentialType
    credential_data: dict  # Validated based on credential_type
    allowed_origin: Optional[str] = Field(
        default=None,
        description="An http or https URL. The credential is sent only to its origin "
        "(scheme, host and port), the part that is stored. Required unless credential_type is none.",
    )


class UpdateCredentialRequest(BaseModel):
    """Request schema for updating a webhook credential."""

    name: Optional[str] = None
    description: Optional[str] = None
    credential_type: Optional[WebhookCredentialType] = None
    credential_data: Optional[dict] = None
    allowed_origin: Optional[str] = Field(
        default=None,
        description="The URL whose origin the credential may be sent to. It changes only "
        "together with credential_data, and is required with it unless the credential type is none.",
    )


class CredentialResponse(BaseModel):
    """Response schema for a webhook credential (never includes sensitive data)."""

    uuid: str
    name: str
    description: Optional[str]
    credential_type: str
    allowed_origin: Optional[str] = None  # None: saved without one, so it is not sent
    created_at: datetime
    updated_at: Optional[datetime]

    class Config:
        from_attributes = True


def _require_text(credential_data: dict, field: str) -> None:
    """422 unless *field* is a string that is not empty. The value is never repeated."""
    value = credential_data[field]
    if not isinstance(value, str) or not value:
        raise HTTPException(
            status_code=422, detail=f"{field} must be a string that is not empty"
        )


def _require_username_or_password(credential_data: dict) -> None:
    """422 unless both are strings and one of them is not empty: an API key is often sent as either one."""
    values = (credential_data["username"], credential_data["password"])
    if not all(isinstance(value, str) for value in values) or not any(values):
        raise HTTPException(
            status_code=422,
            detail="username and password must be strings, and one of them must not be empty",
        )


def _refuse_host_header(header_name: str) -> None:
    """The URL, whose origin is checked, is the only thing that names the host of a request."""
    if header_name.strip().lower() == "host":
        raise HTTPException(
            status_code=422,
            detail="header_name cannot be Host: the URL names the host of the request",
        )


def _require_sendable_value(credential_data: dict, field: str) -> None:
    """422 unless *field* is text that can be the value of a header. The value is never repeated."""
    _require_text(credential_data, field)
    if why_unsendable({"X-Value": credential_data[field]}):
        raise HTTPException(
            status_code=422,
            detail=f"{field} cannot be sent in a header: it has a space at one of its ends, "
            "a line break, or a character that is not ASCII text",
        )


def _require_sendable_header(
    credential_data: dict, name_field: str, value_field: str
) -> None:
    """422 unless the two fields make a header that can be sent, other than Host."""
    _require_text(credential_data, name_field)
    _require_sendable_value(credential_data, value_field)
    name = credential_data[name_field]
    _refuse_host_header(name)
    if why_unsendable({name: credential_data[value_field]}):
        raise HTTPException(
            status_code=422,
            detail=f"{name_field} is not the name of a header that can be sent",
        )


def validate_credential_data(
    credential_type: WebhookCredentialType, credential_data: dict
) -> None:
    """Validate that credential_data matches the expected structure for the credential type.

    Args:
        credential_type: The type of credential
        credential_data: The credential data to validate

    Raises:
        HTTPException: If validation fails
    """
    if credential_type == WebhookCredentialType.NONE:
        # No data required
        return

    if credential_type == WebhookCredentialType.API_KEY:
        if "header_name" not in credential_data or "api_key" not in credential_data:
            raise HTTPException(
                status_code=400,
                detail="API Key credential requires 'header_name' and 'api_key' fields",
            )
        _require_sendable_header(credential_data, "header_name", "api_key")

    elif credential_type == WebhookCredentialType.BEARER_TOKEN:
        if "token" not in credential_data:
            raise HTTPException(
                status_code=400,
                detail="Bearer Token credential requires 'token' field",
            )
        _require_sendable_value(credential_data, "token")

    elif credential_type == WebhookCredentialType.BASIC_AUTH:
        if "username" not in credential_data or "password" not in credential_data:
            raise HTTPException(
                status_code=400,
                detail="Basic Auth credential requires 'username' and 'password' fields",
            )
        _require_username_or_password(credential_data)

    elif credential_type == WebhookCredentialType.CUSTOM_HEADER:
        if (
            "header_name" not in credential_data
            or "header_value" not in credential_data
        ):
            raise HTTPException(
                status_code=400,
                detail="Custom Header credential requires 'header_name' and 'header_value' fields",
            )
        _require_sendable_header(credential_data, "header_name", "header_value")


def _data_with_allowed_origin(
    credential_type: WebhookCredentialType,
    credential_data: dict,
    allowed_origin: Optional[str],
) -> dict:
    """*credential_data* as it is stored, with the origin the request field names.

    Raises:
        HTTPException: 422 when the origin is missing for a type that needs one, or is not usable
    """
    if allowed_origin is None:
        if credential_type == WebhookCredentialType.NONE:
            return with_allowed_origin(credential_data, None)
        raise HTTPException(
            status_code=422,
            detail="allowed_origin is required: the URL this credential may be sent to. "
            "To change a credential, type the secret again together with allowed_origin",
        )
    origin = normalized_origin(allowed_origin)
    if origin is None:
        raise HTTPException(
            status_code=422,
            detail="allowed_origin must be an http or https URL with a host and no {{template}}",
        )
    return with_allowed_origin(credential_data, origin)


async def _stored_type(
    credential_uuid: str, organization_id: int
) -> WebhookCredentialType:
    stored = await db_client.get_credential_by_uuid(credential_uuid, organization_id)
    if not stored:
        raise HTTPException(status_code=404, detail="Credential not found")
    return WebhookCredentialType(stored.credential_type)


async def _checked_update(
    credential_uuid: str, organization_id: int, request: UpdateCredentialRequest
) -> tuple[Optional[WebhookCredentialType], Optional[dict]]:
    """The type and the data *request* writes, checked against the type the credential will have.

    ``None`` is left as it is stored.

    Raises:
        HTTPException: 404 for an unknown credential; 400 or 422 when the type, the secret and the
            origin do not belong together
    """
    new_type = request.credential_type
    if request.credential_data is not None:
        # Written together with the data, so the two always match.
        new_type = new_type or await _stored_type(credential_uuid, organization_id)
        validate_credential_data(new_type, request.credential_data)
        return new_type, _data_with_allowed_origin(
            new_type, request.credential_data, request.allowed_origin
        )
    if request.allowed_origin is not None:
        raise HTTPException(
            status_code=422,
            detail="allowed_origin changes only with the secret: type the secret again "
            "(send credential_data together with allowed_origin)",
        )
    if new_type is None or new_type == WebhookCredentialType.NONE:
        return new_type, None
    if new_type != await _stored_type(credential_uuid, organization_id):
        raise HTTPException(
            status_code=422,
            detail="credential_type changes only with its secret: type the secret again "
            "(send credential_data together with allowed_origin)",
        )
    return None, None


def build_credential_response(credential) -> CredentialResponse:
    """Build a response from a credential model (excluding sensitive data)."""
    return CredentialResponse(
        uuid=credential.credential_uuid,
        name=credential.name,
        description=credential.description,
        credential_type=credential.credential_type,
        allowed_origin=allowed_origin_of(credential),
        created_at=credential.created_at,
        updated_at=credential.updated_at,
    )


@router.get(
    "/",
    **sdk_expose(
        method="list_credentials",
        description="List webhook credentials available to the authenticated organization.",
    ),
)
async def list_credentials(
    user: UserModel = Depends(get_user),
) -> List[CredentialResponse]:
    """
    List all webhook credentials for the user's organization.

    Returns:
        List of credentials (without sensitive data)
    """
    if not user.selected_organization_id:
        raise HTTPException(
            status_code=400, detail="No organization selected for the user"
        )

    credentials = await db_client.get_credentials_for_organization(
        user.selected_organization_id
    )

    return [build_credential_response(cred) for cred in credentials]


@router.post("/")
async def create_credential(
    request: CreateCredentialRequest,
    user: UserModel = Depends(get_user),
) -> CredentialResponse:
    """
    Create a new webhook credential.

    Args:
        request: The credential creation request

    Returns:
        The created credential (without sensitive data)
    """
    if not user.selected_organization_id:
        raise HTTPException(
            status_code=400, detail="No organization selected for the user"
        )

    # Validate credential data structure
    validate_credential_data(request.credential_type, request.credential_data)
    credential_data = _data_with_allowed_origin(
        request.credential_type, request.credential_data, request.allowed_origin
    )

    try:
        credential = await db_client.create_credential(
            organization_id=user.selected_organization_id,
            user_id=user.id,
            name=request.name,
            description=request.description,
            credential_type=request.credential_type.value,
            credential_data=credential_data,
        )

        return build_credential_response(credential)

    except Exception as e:
        # Handle unique constraint violation
        if "unique_org_credential_name" in str(e):
            raise HTTPException(
                status_code=409,
                detail=f"A credential with the name '{request.name}' already exists",
            )
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{credential_uuid}")
async def get_credential(
    credential_uuid: str,
    user: UserModel = Depends(get_user),
) -> CredentialResponse:
    """
    Get a specific webhook credential by UUID.

    Args:
        credential_uuid: The UUID of the credential

    Returns:
        The credential (without sensitive data)
    """
    if not user.selected_organization_id:
        raise HTTPException(
            status_code=400, detail="No organization selected for the user"
        )

    credential = await db_client.get_credential_by_uuid(
        credential_uuid, user.selected_organization_id
    )

    if not credential:
        raise HTTPException(status_code=404, detail="Credential not found")

    return build_credential_response(credential)


@router.put("/{credential_uuid}")
async def update_credential(
    credential_uuid: str,
    request: UpdateCredentialRequest,
    user: UserModel = Depends(get_user),
) -> CredentialResponse:
    """
    Update a webhook credential.

    Args:
        credential_uuid: The UUID of the credential to update
        request: The update request

    Returns:
        The updated credential (without sensitive data)
    """
    if not user.selected_organization_id:
        raise HTTPException(
            status_code=400, detail="No organization selected for the user"
        )

    credential_type, credential_data = await _checked_update(
        credential_uuid, user.selected_organization_id, request
    )

    try:
        credential = await db_client.update_credential(
            credential_uuid=credential_uuid,
            organization_id=user.selected_organization_id,
            name=request.name,
            description=request.description,
            credential_type=credential_type.value if credential_type else None,
            credential_data=credential_data,
        )

        if not credential:
            raise HTTPException(status_code=404, detail="Credential not found")

        return build_credential_response(credential)

    except HTTPException:
        raise
    except Exception as e:
        if "unique_org_credential_name" in str(e):
            raise HTTPException(
                status_code=409,
                detail=f"A credential with the name '{request.name}' already exists",
            )
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{credential_uuid}")
async def delete_credential(
    credential_uuid: str,
    user: UserModel = Depends(get_user),
) -> dict:
    """
    Delete (soft delete) a webhook credential.

    Args:
        credential_uuid: The UUID of the credential to delete

    Returns:
        Success message
    """
    if not user.selected_organization_id:
        raise HTTPException(
            status_code=400, detail="No organization selected for the user"
        )

    deleted = await db_client.delete_credential(
        credential_uuid, user.selected_organization_id
    )

    if not deleted:
        raise HTTPException(status_code=404, detail="Credential not found")

    return {"status": "deleted", "uuid": credential_uuid}
