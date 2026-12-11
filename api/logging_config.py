import contextvars
import logging
import os
import sys

import loguru
from pipecat.utils.run_context import run_id_var

from api.constants import (
    ENVIRONMENT,
    LOG_COMPRESSION,
    LOG_FILE_PATH,
    LOG_LEVEL,
    LOG_RETENTION,
    LOG_ROTATION_SIZE,
    SERIALIZE_LOG_OUTPUT,
)
from api.enums import Environment
from api.errors.failure import origins_only
from api.services.security.redaction import (
    UNROUTED,
    redact_log_record,
    refresh_secret_values,
)
from api.utils.worker import get_worker_id, is_worker_process

# Track if logging has been initialized
_logging_initialized = False

_FALLBACK_ERROR_CLASSIFICATION = {
    "error_owner": "operator",
    "error_type": "system_error",
    "error_source": "platform",
    "error_code": "unclassified-error",
}


class InterceptHandler(logging.Handler):
    """
    Intercept standard library logging calls and redirect them to loguru.
    This allows us to capture uvicorn and other library logs through loguru.
    A library line keeps only the origin of each URL in it: the MCP SDK and the HTTP clients write the whole
    tenant URL, a key in its path included (RUL-r1-4).
    """

    def emit(self, record):
        # Get corresponding Loguru level if it exists
        try:
            level = loguru.logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        # Use the original record's information instead of trying to find the caller
        # This preserves the logger name (e.g., "uvicorn.access") in the logs
        loguru.logger.patch(lambda r: r.update(name=record.name)).opt(
            exception=record.exc_info
        ).log(level, origins_only(record.getMessage()))


# The ASGI scope of the request being served, set by RequestScopeForLogs. uvicorn writes
# its access and WebSocket lines from inside the send() the app calls, so in the request's
# context, after Starlette's router has put the matched route into that same scope.
_request_scope: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "request_scope", default=None
)


class RequestScopeForLogs:
    """ASGI middleware: the scope of the request being served, for RouteTemplateFilter.

    The variable is not reset when the request ends. Under uvicorn each request runs in
    its own task and its context dies with it; a reset would empty the variable before
    ServerErrorMiddleware, outside this middleware, sends the 500 of an unhandled
    exception, and that line would lose its route template. Under TestClient or
    httpx.ASGITransport the scope stays in the caller's context until the next request.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        _request_scope.set(scope)
        await self.app(scope, receive, send)


class RouteTemplateFilter(logging.Filter):
    """uvicorn's access and WebSocket lines name a request by its route template, never by its path or query.

    The path carries capability tokens (public download links, the carrier media socket,
    embed and signaling sessions) and the query carries socket tokens (VOZ-N0-45). Set on
    the uvicorn loggers, not on a handler, so every handler gets the rewritten line: the
    log sinks through InterceptHandler and Sentry's breadcrumbs. Every string argument
    that starts with "/" becomes the template of the innermost route the router matched
    (for a mounted app, the sub-app's own route, without the mount prefix: composing it
    with root_path would log the real values of a mount with parameters), or UNROUTED
    when there is none (a 404, a CORS preflight a middleware answers, a line outside a
    request).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            route = (_request_scope.get() or {}).get("route")
            template = getattr(route, "path", None) or UNROUTED
            record.args = tuple(
                template if isinstance(arg, str) and arg.startswith("/") else arg
                for arg in record.args
            )
        return True


route_template_filter = RouteTemplateFilter()


def enrich_log_record(record):
    """Inject run context and conservatively classify every ERROR record."""

    extra = record["extra"]
    extra["run_id"] = run_id_var.get()

    if record["level"].no < logging.ERROR:
        return

    required_fields = _FALLBACK_ERROR_CLASSIFICATION.keys()
    has_explicit_classification = all(extra.get(field) for field in required_fields)
    if has_explicit_classification:
        extra["classified"] = True
        extra.setdefault("classification_mode", "explicit")
        return

    # An incomplete classification is not safe enough for customer routing. Assign
    # the whole record to the operator so no partial user attribution leaks through.
    extra.update(_FALLBACK_ERROR_CLASSIFICATION)
    extra["classified"] = True
    extra["classification_mode"] = "fallback"


def patch_log_record(record):
    """Single loguru patcher: run context and classification, then redaction with
    the secret set setup_logging computed (refresh_secret_values), so the hot path
    never scans os.environ."""
    enrich_log_record(record)
    redact_log_record(record)


def setup_logging():
    """Set up logging for the main application"""
    global _logging_initialized

    # Return early if already initialized
    if _logging_initialized:
        return

    log_level = LOG_LEVEL

    # Don't setup logging in test environment
    if ENVIRONMENT == Environment.TEST.value:
        return

    # Remove default loguru handler
    try:
        loguru.logger.remove(0)
    except ValueError:
        # Handler might already be removed
        pass

    # Configure the shared core so ALL logger references (including ones imported
    # before this runs) get the same run and ownership metadata.
    refresh_secret_values()
    loguru.logger.configure(
        extra={"run_id": None},
        patcher=patch_log_record,
    )
    patched = loguru.logger

    log_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} | <level>{level}</level> | [run_id={extra[run_id]}] | {file.name}:{line} | {message}"

    # Add handler - either file or console
    if LOG_FILE_PATH:
        # Determine the actual log file path
        actual_log_path = LOG_FILE_PATH

        # If we're in a worker process, append worker ID to the filename
        if is_worker_process():
            worker_id = get_worker_id()
            # Split the path to insert worker ID before extension
            base_path, ext = os.path.splitext(LOG_FILE_PATH)
            actual_log_path = f"{base_path}-worker-{worker_id}{ext}"

        patched.add(
            actual_log_path,
            format=log_format,
            level=log_level,
            serialize=SERIALIZE_LOG_OUTPUT,  # Use JSON serialization for structured logs
            enqueue=True,  # Thread-safe writing
            backtrace=True,  # Include full traceback in exceptions
            diagnose=False,  # Don't include local variables in traceback for security
            rotation=LOG_ROTATION_SIZE,  # Rotate when file reaches size limit
            retention=LOG_RETENTION,  # Keep old logs for this duration
            compression=LOG_COMPRESSION,  # Compress rotated logs
        )
    else:
        # Console handler - the container path. `serialize` has to be honoured
        # here too and not only on the file sink above: under an orchestrator
        # stdout IS the log transport, so a plain-text line reaches the log
        # backend as one opaque string with no level, run_id, or error
        # classification to query on. Colour and JSON are mutually exclusive:
        # loguru still renders `format` into the serialized record's `text`
        # field, so leaving colorize on embeds ANSI escapes in the JSON.
        #
        # diagnose=False for the same reason the file sink sets it - loguru
        # defaults it to True, which annotates every traceback frame with the
        # values of its local variables.
        patched.add(
            sys.stdout,
            format=log_format,
            level=log_level,
            serialize=SERIALIZE_LOG_OUTPUT,
            colorize=not SERIALIZE_LOG_OUTPUT,
            backtrace=True,
            diagnose=False,
            # Formatting and the write happen on loguru's worker thread, so a slow
            # stdout pipe does not stall the caller; the record is still pickled
            # on the caller's thread.
            enqueue=True,
        )

    loguru.logger = patched

    # Intercept standard library logging (uvicorn, etc.) and redirect to loguru
    # Set level to INFO to avoid debug logs from libraries
    logging.basicConfig(handlers=[InterceptHandler()], level=logging.INFO, force=True)

    # Specifically intercept uvicorn loggers with INFO level; their request lines name the route template, never the path (RouteTemplateFilter).
    for logger_name in ["uvicorn", "uvicorn.error", "uvicorn.access"]:
        logging_logger = logging.getLogger(logger_name)
        logging_logger.handlers = [InterceptHandler()]
        logging_logger.setLevel(logging.INFO)
        logging_logger.propagate = False
        logging_logger.addFilter(route_template_filter)

    # Library loggers kept at WARNING: the MCP SDK logs a line per request lifecycle event, and httpx/httpx2 log
    # every request at INFO with its whole URL, a tenant key in the path included (VOZ-N0-44). Failures still
    # reach the log through the callers' own lines. Child loggers inherit.
    for library in ("mcp", "httpx", "httpx2"):
        logging.getLogger(library).setLevel(logging.WARNING)

    _logging_initialized = True
