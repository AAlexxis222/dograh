"""Pre-call HTTP data fetch for StartCall node.

Executes an HTTP request before a voice call starts to enrich the
call context with data from external systems (CRM, ERP, etc.).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from api.db import db_client
from api.errors.failure import (
    DograhFailure,
    ErrorSource,
    ErrorType,
    classify_exception,
    classify_http_response,
    log_failure,
    url_origin,
)
from api.services.security.credential_origin import (
    CredentialOriginRefused,
    auth_header_for,
)
from api.services.security.egress_guard import EgressBlocked, guard_egress
from api.services.workflow.initial_context import merge_external_initial_context

PRE_CALL_FETCH_TIMEOUT_SECONDS = 10
_URL_HINT = (
    "point the pre-call fetch URL at a public http(s) endpoint: private, loopback, "
    "link-local and internal service addresses are not reachable"
)


def _log_config_failure(
    code: str,
    internal_message: str,
    external_message: str,
    *,
    organization_id: int,
    workflow_id: int,
) -> None:
    """Log a pre-call fetch failure the tenant's configuration caused (user-owned, not retryable)."""
    log_failure(
        DograhFailure(
            source=ErrorSource.INTEGRATION,
            type=ErrorType.CONFIG_ERROR,
            code=code,
            internal_message=internal_message,
            external_message=external_message,
            provider="pre-call-fetch",
            error_owner="user",
            retryable=False,
        ),
        organization_id=organization_id,
        workflow_id=workflow_id,
    )


@dataclass(frozen=True)
class PreCallFetchResult:
    initial_context: dict = field(default_factory=dict)
    # The hook's `model_overrides` exactly as returned, or None when absent.
    # It is validated where it is applied, after the caller is connected, so
    # a malformed value is rejected there rather than failing the fetch.
    model_overrides: Any = None
    outcome: str = "unavailable"


def _extract_model_overrides(response_data: dict) -> Any:
    container = response_data.get("call_inbound")
    if not isinstance(container, dict):
        container = response_data
    return container.get("model_overrides")


def _extract_initial_context(response_data: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the context variables out of a pre-call fetch response.

    The canonical key is ``initial_context``. The legacy ``dynamic_variables``
    key is still accepted for backward compatibility, so existing endpoints
    keep working; ``initial_context`` takes precedence when both are present.

    Either key may appear at the top level or nested under ``call_inbound``:
        {"call_inbound": {"initial_context": {...}}} | {"initial_context": {...}}
        {"call_inbound": {"dynamic_variables": {...}}} | {"dynamic_variables": {...}}
    """
    container = response_data.get("call_inbound")
    if not isinstance(container, dict):
        container = response_data

    for key in ("initial_context", "dynamic_variables"):
        value = container.get(key)
        if isinstance(value, dict):
            # Pre-call fetch may enrich or override call-level context, including
            # the greeting. Only reserved run-owned metadata is discarded.
            return merge_external_initial_context({}, value)

    return {}


async def execute_pre_call_fetch(
    *,
    url: str,
    credential_uuid: Optional[str],
    call_context_vars: Dict[str, Any],
    workflow_id: int,
    organization_id: int,
) -> Dict[str, Any]:
    """Compatibility wrapper for callers that only consume context enrichment."""
    result = await execute_pre_call_fetch_result(
        url=url,
        credential_uuid=credential_uuid,
        call_context_vars=call_context_vars,
        workflow_id=workflow_id,
        organization_id=organization_id,
    )
    return result.initial_context


async def execute_pre_call_fetch_result(
    *,
    url: str,
    credential_uuid: Optional[str],
    call_context_vars: Dict[str, Any],
    workflow_id: int,
    organization_id: int,
    workflow_run_id: int | None = None,
) -> PreCallFetchResult:
    """Execute a POST request to fetch data before a call starts.

    Sends a standardized payload with call metadata (agent_id, from/to numbers).
    The response JSON is returned as a dict to be merged into initial_context.

    Returns:
        Context and the raw model-override envelope on success, an unavailable
        outcome on network failure.
    """
    # Build standardized payload
    payload = {
        "event": "call_inbound",
        "call_inbound": {
            "agent_id": workflow_id,
            "from_number": call_context_vars.get("caller_number", ""),
            "to_number": call_context_vars.get("called_number", ""),
        },
    }

    # Build headers
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if workflow_run_id is not None:
        headers["Idempotency-Key"] = f"dograh-pre-call-{workflow_run_id}"
        payload["call_inbound"]["workflow_run_id"] = workflow_run_id

    if credential_uuid:
        try:
            credential = await db_client.get_credential_by_uuid(
                credential_uuid, organization_id
            )
            if credential:
                headers.update(auth_header_for(credential, url))
            else:
                _log_config_failure(
                    "pre-call-fetch-credential-not-found",
                    "Pre-call fetch credential was not found",
                    "The credential configured for pre-call fetch no longer exists.",
                    organization_id=organization_id,
                    workflow_id=workflow_id,
                )
        except CredentialOriginRefused as e:
            _log_config_failure(
                "pre-call-fetch-credential-refused",
                str(e),
                f"The pre-call fetch credential was not sent: {e.reason}. {e.hint}",
                organization_id=organization_id,
                workflow_id=workflow_id,
            )
            return PreCallFetchResult()
        except Exception as e:
            log_failure(
                classify_exception(
                    e,
                    source=ErrorSource.INTEGRATION,
                    provider="pre-call-fetch",
                    error_owner="user",
                ),
                organization_id=organization_id,
                workflow_id=workflow_id,
            )

    logger.info(f"Pre-call fetch: POST {url_origin(url)}")

    try:
        # The tenant sets this URL: the guard decides where the request may go. With the guard off the
        # DEPLOYMENT_MODE check runs, as for custom tools and the transfer resolver (in OSS mode it lets it through).
        target = await guard_egress(url, field="pre_call_fetch_url", hint=_URL_HINT)
        async with target.httpx_client(
            timeout=PRE_CALL_FETCH_TIMEOUT_SECONDS
        ) as client:
            response = await client.post(url, headers=headers, json=payload)

            try:
                response_data = response.json()
            except Exception:
                response_data = {}

            if response.is_success:
                if not isinstance(response_data, dict):
                    _log_config_failure(
                        "pre-call-fetch-invalid-response",
                        "Pre-call fetch response was not a JSON object",
                        "The pre-call fetch endpoint returned an invalid response.",
                        organization_id=organization_id,
                        workflow_id=workflow_id,
                    )
                    return PreCallFetchResult()

                # Extract the variables to merge into initial_context. Prefers
                # the canonical `initial_context` key, falling back to the
                # legacy `dynamic_variables` key for backward compatibility.
                initial_context_vars = _extract_initial_context(response_data)

                logger.info(
                    f"Pre-call fetch: success ({response.status_code}), "
                    f"initial_context keys: {list(initial_context_vars.keys())}"
                )
                return PreCallFetchResult(
                    initial_context=initial_context_vars,
                    model_overrides=_extract_model_overrides(response_data),
                    outcome="completed",
                )
            else:
                log_failure(
                    classify_http_response(
                        response.status_code,
                        f"Pre-call fetch returned HTTP {response.status_code}: "
                        f"{response.text[:200]}",
                        source=ErrorSource.INTEGRATION,
                        provider="pre-call-fetch",
                        error_owner="user",
                    ),
                    organization_id=organization_id,
                    workflow_id=workflow_id,
                )
                return PreCallFetchResult()

    except EgressBlocked as e:
        _log_config_failure(
            "pre-call-fetch-url-blocked",
            str(e),
            f"The pre-call fetch URL was refused: {e.reason}. {e.hint}",
            organization_id=organization_id,
            workflow_id=workflow_id,
        )
        return PreCallFetchResult()
    except httpx.TimeoutException as e:
        log_failure(
            classify_exception(
                e,
                source=ErrorSource.INTEGRATION,
                provider="pre-call-fetch",
                error_owner="user",
            ),
            organization_id=organization_id,
            workflow_id=workflow_id,
        )
        return PreCallFetchResult()
    except httpx.RequestError as e:
        log_failure(
            classify_exception(
                e,
                source=ErrorSource.INTEGRATION,
                provider="pre-call-fetch",
                error_owner="user",
            ),
            organization_id=organization_id,
            workflow_id=workflow_id,
        )
        return PreCallFetchResult()
    except Exception as e:
        log_failure(
            classify_exception(
                e,
                source=ErrorSource.INTEGRATION,
                provider="pre-call-fetch",
                error_owner="user",
            ),
            organization_id=organization_id,
            workflow_id=workflow_id,
        )
        return PreCallFetchResult()
