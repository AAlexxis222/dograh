"""Voice discovery using an organization's saved provider connection."""

import asyncio
from random import choice

import httpx
from fastapi import HTTPException
from loguru import logger

from api.db import db_client
from api.schemas.voices import VoicesResponse
from api.services.configuration.voice_catalog_adapters import (
    VOICE_CATALOGS,
    VoiceListTooLarge,
    VoiceQuery,
    create_voice_catalog,
)
from api.services.security.egress_guard import (
    EgressBlocked,
    EgressTarget,
    RefusalKind,
    ResponseBodyRefused,
    check_service_url,
)


def _listing_failed(name: str) -> HTTPException:
    """The answer to a listing that got no usable reply from the provider: the same request may work later."""
    return HTTPException(
        status_code=502, detail=f"Could not load voices from {name}. Try again."
    )


def _url_refused(name: str, exc: ValueError) -> HTTPException:
    """The answer to a listing whose URL failed its check: a host that did not resolve is a network failure."""
    if isinstance(exc, EgressBlocked) and exc.kind is RefusalKind.UNRESOLVED:
        return _listing_failed(name)
    return HTTPException(status_code=400, detail=f"Invalid {name} connection base URL")


def _status_refused(name: str, provider: str, status_code: int) -> HTTPException:
    """The answer to a listing the provider turned down with ``status_code``."""
    if status_code in {401, 403}:
        permission = (
            "Voices read permission"
            if provider == "elevenlabs"
            else "voice catalog permissions"
        )
        return HTTPException(
            status_code=400,
            detail=f"{name} could not list voices. Check the connection's API key and its {permission}.",
        )
    if status_code == 429:
        return HTTPException(
            status_code=429,
            detail=f"{name} voice requests are rate limited. Try again shortly.",
        )
    return _listing_failed(name)


async def get_connection_voices(
    provider: str,
    organization_id: int,
    connection_uuid: str,
    *,
    model: str | None = None,
    language: str | None = None,
    q: str | None = None,
    gender: str | None = None,
    accent: str | None = None,
) -> VoicesResponse:
    catalog_type = VOICE_CATALOGS.get(provider)
    if catalog_type is None:
        raise HTTPException(
            status_code=400, detail="Voice catalog is not supported for this provider"
        )
    name = catalog_type.name
    connection = await db_client.get_provider_connection(
        organization_id, connection_uuid
    )
    if connection is None:
        raise HTTPException(status_code=404, detail="Provider connection not found")
    if connection.provider != provider:
        raise HTTPException(
            status_code=400, detail=f"Select a {name} provider connection"
        )
    keys = connection.credentials.get("api_key")
    # Select from the pool once; pagination must keep using the same account.
    api_key = choice(keys) if isinstance(keys, list) and keys else keys
    if catalog_type.auth_header and (
        not isinstance(api_key, str) or not api_key.strip()
    ):
        raise HTTPException(
            status_code=400, detail=f"Add an API key to the {name} connection"
        )
    # Where the listing connects: without a URL (a static catalog) there is no request to guard.
    target = EgressTarget()
    try:
        catalog = create_voice_catalog(
            provider,
            api_key=api_key,
            base_url=connection.connection_settings.get("base_url"),
        )
        if catalog.url:
            # Every page and listing of a catalog is on this URL's host, and the client reaches no other.
            target = await asyncio.to_thread(
                check_service_url, catalog.url, field="base_url"
            )
    except ValueError as exc:
        raise _url_refused(name, exc) from None

    try:
        async with (
            asyncio.timeout(30),
            target.httpx_client(timeout=10) as client,
        ):
            voices = await catalog.voices(
                client, VoiceQuery(model, language, q, gender, accent)
            )
    except (TimeoutError, httpx.TimeoutException):
        raise HTTPException(
            status_code=504, detail=f"{name} took too long to load voices. Try again."
        ) from None
    except (ResponseBodyRefused, VoiceListTooLarge) as exc:
        # Our own limits: asking again gets the same answer, and their text holds nothing of the provider's.
        logger.warning(
            f"Voice list of {name} refused, connection {connection_uuid} "
            f"(organization {organization_id}): {exc}"
        )
        raise HTTPException(
            status_code=502, detail=f"Could not load voices from {name}: {exc}."
        ) from None
    except httpx.HTTPStatusError as exc:
        raise _status_refused(name, provider, exc.response.status_code) from None
    except (
        httpx.HTTPError,
        httpx.InvalidURL,  # a cursor too long for a URL
        RecursionError,  # JSON nested too deep
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ):
        # Provider bodies/request exceptions can contain credentials or account
        # details. Never return or log them.
        raise _listing_failed(name) from None

    # Language/model compatibility is provider-specific and handled by adapters.
    # Preserve provider search semantics, apply remaining filters, and deduplicate.
    filtered = {}
    for voice in voices:
        if (
            gender
            and "gender" not in catalog.server_filters
            and (voice.gender or "").casefold() != gender.casefold()
        ):
            continue
        if (
            accent
            and "accent" not in catalog.server_filters
            and (voice.accent or "").casefold() != accent.casefold()
        ):
            continue
        if (
            q
            and "q" not in catalog.server_filters
            and q.casefold()
            not in " ".join(
                filter(None, (voice.voice_id, voice.name, voice.description))
            ).casefold()
        ):
            continue
        filtered[voice.voice_id] = voice
    return VoicesResponse(
        provider=provider,
        voices=sorted(filtered.values(), key=lambda voice: voice.name.casefold()),
    )
