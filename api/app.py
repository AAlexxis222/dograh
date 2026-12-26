"""Set up logging before importing anything else"""

import sentry_sdk

from api.constants import (
    CORS_ALLOWED_ORIGINS,
    DEPLOYMENT_MODE,
    ENABLE_TELEMETRY,
    SENTRY_DSN,
)
from api.logging_config import ENVIRONMENT, setup_logging
from api.services.observability.route_template import RequestScopeForLogs
from api.services.security.sentry_scrub import (
    scrub_sentry_breadcrumb,
    scrub_sentry_event,
)

# Set up logging and get the listener for cleanup
setup_logging()


if SENTRY_DSN and (
    DEPLOYMENT_MODE != "oss" or (DEPLOYMENT_MODE == "oss" and ENABLE_TELEMETRY)
):
    sentry_sdk.init(
        dsn=SENTRY_DSN,
        send_default_pii=False,
        # Frame locals never leave the process: decrypt holds the credential master
        # key and other frames hold decrypted credentials. The log sinks keep
        # diagnose=False for the same reason (logging_config.py).
        include_local_variables=False,
        # No request body: a tool or telephony configuration carries tenant
        # credentials, under header names Sentry's denylist does not know.
        max_request_body_size="never",
        # Every event and breadcrumb is rebuilt from an allowlist of fields
        # (api/services/security/sentry_scrub.py): the inbound request leaves as
        # its method and the origin of its URL, every text is scrubbed, and a
        # field the SDK adds later does not leave until it is listed.
        before_send=scrub_sentry_event,
        before_breadcrumb=scrub_sentry_breadcrumb,
        environment=ENVIRONMENT,
    )
    print(f"Sentry initialized in environment: {ENVIRONMENT}")


from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api.constants import REDIS_URL
from api.errors.mps import MPS_UNAVAILABLE_PUBLIC_MESSAGE, MPSUnavailableError
from api.mcp_server import mcp
from api.routes.main import router as main_router
from api.services.configuration.cascade import (
    WorkflowDefinitionMissingError,
    WorkflowDefinitionNotVisibleError,
)
from api.services.configuration.credential_refs import (
    CredentialRedacted,
    CredentialRefUnresolved,
    CredentialValueRefused,
)
from api.services.configuration.masking import MaskedSecretUnmatched
from api.services.organization_workflow_configuration_defaults import (
    OrganizationWorkflowConfigurationRejected,
)
from api.services.pipecat.prompt_cache import close_prompt_cache
from api.services.pipecat.recording_audio_cache import handle_recording_cache_sync
from api.services.pipecat.tracing_config import (
    handle_langfuse_sync,
    load_all_org_langfuse_credentials,
)
from api.services.pipecat.tts_cache.runtime import close_speech_cache
from api.services.runtime.cell_startup import assert_cell_startup_config
from api.services.security.credential_box import CredentialUnreadable
from api.services.telephony.providers.twilio.region import RegionError
from api.services.worker_sync.manager import (
    WorkerSyncManager,
    set_worker_sync_manager,
)
from api.services.worker_sync.protocol import WorkerSyncEventType
from api.tasks.arq import get_arq_redis

API_PREFIX = "/api/v1"

mcp_app = mcp.http_app(path="/", stateless_http=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    assert_cell_startup_config()
    async with mcp_app.lifespan(app):
        # warmup arq pool
        await get_arq_redis()

        # Pre-register all org-specific Langfuse exporters so they're ready
        # before any pipeline runs, without per-call DB lookups.
        await load_all_org_langfuse_credentials()

        # Start cross-worker sync manager so config changes propagate to all workers
        sync_manager = WorkerSyncManager(REDIS_URL)
        sync_manager.register(
            WorkerSyncEventType.LANGFUSE_CREDENTIALS, handle_langfuse_sync
        )
        sync_manager.register(
            WorkerSyncEventType.RECORDINGS, handle_recording_cache_sync
        )
        await sync_manager.start()
        set_worker_sync_manager(sync_manager)

        from api.services.observability import loop_exceptions, loop_lag, metrics
        from api.services.observability.call_events import (
            delivery as call_event_delivery,
        )

        call_event_delivery.start()

        # Event-loop lag gauge — per-pod saturation signal read off
        # /health/active-calls during autoscaling load tests.
        metrics.start()
        loop_lag.start()
        # Routes exceptions that escape tasks and timer callbacks; demotes one
        # known aioice teardown race and leaves everything else at ERROR.
        loop_exceptions.install()

        try:
            yield  # Run app
        finally:
            logger.info("Starting graceful shutdown...")
            from api.services.workflow.text_chat_stream import (
                finish_streaming_text_chat_turns,
            )

            await finish_streaming_text_chat_turns()
            await call_event_delivery.shutdown()
            try:
                await sync_manager.stop()
            finally:
                try:
                    try:
                        await close_speech_cache()
                    finally:
                        await close_prompt_cache()
                finally:
                    await loop_lag.stop()
                    metrics.stop()


app = FastAPI(
    title="Dograh API",
    description="API for the Dograh app",
    version="1.0.0",
    openapi_url=f"{API_PREFIX}/openapi.json",
    lifespan=lifespan,
    servers=[
        {"url": "https://api.dograh.com", "description": "Production"},
        {"url": "http://localhost:8000", "description": "Local development"},
    ],
)


@app.exception_handler(MPSUnavailableError)
async def handle_mps_unavailable_error(
    _request: Request,
    _exc: MPSUnavailableError,
) -> JSONResponse:
    """Tell callers this is a Dograh outage, not invalid customer config."""

    return JSONResponse(
        status_code=503,
        content={"detail": MPS_UNAVAILABLE_PUBLIC_MESSAGE},
    )


# One route does not use these handlers: the inbound telephony webhook answers
# the carrier with a hangup instruction instead, because a JSON error body
# means nothing to a carrier and a failed webhook is a dropped call.
@app.exception_handler(WorkflowDefinitionMissingError)
async def handle_workflow_definition_missing(
    _request: Request,
    exc: WorkflowDefinitionMissingError,
) -> JSONResponse:
    """A run cannot start without a definition to bind its configuration to.

    Some of these callers are unauthenticated (the public embed), so the body
    says what happened and the identifiers stay in the log.
    """

    logger.warning("workflow definition missing: {}", exc)
    return JSONResponse(
        status_code=400, content={"detail": "Workflow has no runnable definition"}
    )


@app.exception_handler(WorkflowDefinitionNotVisibleError)
async def handle_workflow_definition_not_visible(
    _request: Request,
    exc: WorkflowDefinitionNotVisibleError,
) -> JSONResponse:
    """The definition belongs to another tenant; the body must not confirm
    which organization owns it."""

    logger.warning("workflow definition not visible: {}", exc)
    return JSONResponse(
        status_code=403,
        content={"detail": "Workflow definition is not available to this organization"},
    )


def _named_error(status_code: int, exc: Any) -> JSONResponse:
    """VOZ-AC-B0-28 body. ``exc`` carries ``code``/``where``/``reason``/``hint``
    (one NamedError base: VOZ-FU-B028-base).

    ``detail`` stays a readable string, as in every other handler here (the UI
    renders it as text); the stable code, reason, hint and where travel in
    ``error`` so a caller can act on them.
    """

    return JSONResponse(
        status_code=status_code,
        content={
            "detail": f"{exc.code}: {exc.reason}. {exc.hint}",
            "error": {
                "code": exc.code,
                "reason": exc.reason,
                "hint": exc.hint,
                "where": exc.where,
            },
        },
    )


@app.exception_handler(RegionError)
async def handle_twilio_region_error(
    _request: Request,
    exc: RegionError,
) -> JSONResponse:
    """A Twilio region cannot be used as configured: answer a named 422."""
    return _named_error(422, exc)


@app.exception_handler(MaskedSecretUnmatched)
async def handle_masked_secret_unmatched(
    _request: Request, exc: MaskedSecretUnmatched
) -> JSONResponse:
    """A masked secret sent back with nothing stored behind it: never stored."""
    return _named_error(422, exc)


@app.exception_handler(OrganizationWorkflowConfigurationRejected)
async def handle_organization_workflow_configuration_rejected(
    _request: Request, exc: OrganizationWorkflowConfigurationRejected
) -> JSONResponse:
    """A document the organization workflow defaults may not hold: never stored."""
    return _named_error(422, exc)


@app.exception_handler(CredentialRefUnresolved)
@app.exception_handler(CredentialRedacted)
@app.exception_handler(CredentialValueRefused)
async def handle_run_credential_error(
    _request: Request,
    exc: CredentialRefUnresolved | CredentialRedacted | CredentialValueRefused,
) -> JSONResponse:
    """A run's credential is unavailable, or a snapshot would store one: fail closed (VOZ-AC-B0-30)."""
    logger.error("run credential error: {}", exc)
    return _named_error(500, exc)


@app.exception_handler(CredentialUnreadable)
async def handle_credential_unreadable(
    _request: Request, exc: CredentialUnreadable
) -> JSONResponse:
    """A stored credential that does not decrypt: fail closed (VOZ-AC-B0-30), never an empty value. ``where`` is the
    table:id:column:path of the leaf; the token is never echoed."""
    logger.error("credential unreadable: {}", exc)
    return _named_error(500, exc)


# Configure CORS.
# OSS is typically deployed with UI and API behind a single reverse proxy
# (same-origin, so CORS does not apply). Keep it permissive without
# credentials — wildcard + credentials is rejected by browsers and unsafe.
# SaaS deployments must set CORS_ALLOWED_ORIGINS to an explicit allowlist.
if DEPLOYMENT_MODE == "oss":
    cors_origins: list[str] = ["*"]
    cors_allow_credentials = False
else:
    if not CORS_ALLOWED_ORIGINS:
        raise RuntimeError(
            "CORS_ALLOWED_ORIGINS must be set to an explicit origin allowlist "
            "when DEPLOYMENT_MODE != 'oss'"
        )
    if "*" in CORS_ALLOWED_ORIGINS:
        raise RuntimeError(
            "CORS_ALLOWED_ORIGINS cannot contain '*' with credentialed requests"
        )
    cors_origins = CORS_ALLOWED_ORIGINS
    cors_allow_credentials = True

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Workflow-Run-Id"],
)


def _add_public_embed_cors_middleware() -> None:
    from api.routes.public_embed import PublicEmbedCORSMiddleware

    app.add_middleware(PublicEmbedCORSMiddleware, api_prefix=API_PREFIX)


_add_public_embed_cors_middleware()

# uvicorn's access and WebSocket lines name each request by its route template, never by
# its path (RouteTemplateFilter in api/services/observability/route_template.py reads the
# scope this exposes).
app.add_middleware(RequestScopeForLogs)

api_router = APIRouter()

# include subrouters here
api_router.include_router(main_router)

# main router with api prefix
app.include_router(api_router, prefix=API_PREFIX)

# Mount the MCP server — agents reach it at /api/v1/mcp over Streamable HTTP,
# authenticating with the same X-API-Key header used by the REST API.
# Mounted under /api/v1 so existing reverse-proxy rules (nginx etc.) route it
# without any extra configuration.
app.mount(f"{API_PREFIX}/mcp", mcp_app)
