"""Each run-start route's answer to a refused start: the one place that maps a refused ``QuotaCheckResult`` to the
HTTP and WebSocket answers. The quota service decides whether a run may start; how the refusal is presented is the
route's. These take the result by its attributes, so a route's test double needs no methods.
"""

from fastapi import HTTPException

from api.errors.masked_secret import MASKED_SECRET_UNMATCHED
from api.services.quota_service import QuotaCheckResult


def is_configuration_refusal(result: QuotaCheckResult) -> bool:
    """The run is refused because a stored secret cannot be re-attached to its configuration."""
    return result.error_code == MASKED_SECRET_UNMATCHED


def start_refusal_error(result: QuotaCheckResult) -> Exception:
    """What an HTTP route raises for a refused start: the configuration refusal itself, else a 402."""
    if is_configuration_refusal(result):
        return result.refusal
    return HTTPException(status_code=402, detail=result.error_message)


def public_start_refusal_error(result: QuotaCheckResult) -> HTTPException:
    """A refused configuration answers 422 with its bare code: the caller is a public API client, not the owner."""
    if is_configuration_refusal(result):
        return HTTPException(
            status_code=422,
            detail={
                "code": result.error_code,
                "reason": "the agent's model configuration cannot start a call",
            },
        )
    return start_refusal_error(result)


def websocket_close_reason(result: QuotaCheckResult) -> str:
    """A close reason holds 123 bytes: a configuration refusal sends its bare code."""
    if is_configuration_refusal(result):
        return result.error_code
    return result.error_message or "Quota exceeded"
