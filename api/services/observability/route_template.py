"""Log lines name a request by its route template, never by its path.

uvicorn writes the path (and query) of each request into its access and WebSocket
lines, and that path carries capability tokens. RequestScopeForLogs exposes the
request's ASGI scope; RouteTemplateFilter rewrites uvicorn's lines from it. UNROUTED is
what stands for a path when no route template is known, here and in Sentry's
transaction (api/services/security/sentry_scrub.py).
"""

import contextvars
import logging

# What stands for a request path when no route template is known (Sentry's
# transaction, uvicorn's request lines below).
UNROUTED = "<unrouted>"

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
