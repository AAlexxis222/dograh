"""Each run-start route's answer to a refused start: the one place that maps a refused ``QuotaCheckResult`` to the
HTTP and WebSocket answers. The quota service decides whether a run may start; how the refusal is presented is the
route's. These take the result by its attributes, so a route's test double needs no methods.
"""

from fastapi import HTTPException

from api.errors.knob_refusal import HTTP_STATUS as KNOB_REFUSAL_STATUS
from api.errors.masked_secret import MASKED_SECRET_UNMATCHED
from api.services.quota_service import QuotaCheckResult

# RFC 6455 §5.5: a close frame carries 125 bytes, two of them the status code.
_CLOSE_REASON_BYTES = 123
# The quota service's code for models that do not resolve or validate; it carries the status it was refused with.
_INVALID_MODEL_CONFIGURATION = "invalid_model_configuration"
# A named refusal is read by its code; its text (reason, where and hint) does not fit in a close reason.
_NAMED_REFUSAL_CODES = frozenset({MASKED_SECRET_UNMATCHED, *KNOB_REFUSAL_STATUS})


def is_configuration_refusal(result: QuotaCheckResult) -> bool:
    """The run is refused because a secret of its configuration cannot be re-attached, or would go to another
    destination than its own."""
    return result.error_code == MASKED_SECRET_UNMATCHED


def start_refusal_error(result: QuotaCheckResult) -> Exception:
    """What an HTTP route raises for a refused start: the configuration refusal itself, else the
    result's own status (402 unless the quota service set another)."""
    if is_configuration_refusal(result):
        return result.refusal
    return HTTPException(
        status_code=getattr(result, "status_code", 402), detail=result.error_message
    )


def public_start_refusal_error(result: QuotaCheckResult) -> HTTPException:
    """A refused configuration answers with its bare code: the caller is a public API client, not the owner."""
    invalid_models = result.error_code == _INVALID_MODEL_CONFIGURATION
    if invalid_models or is_configuration_refusal(result):
        return HTTPException(
            status_code=result.status_code if invalid_models else 422,
            detail={
                "code": result.error_code,
                "reason": "the agent's model configuration cannot start a call",
            },
        )
    return start_refusal_error(result)


def websocket_close_reason(result: QuotaCheckResult) -> str:
    """A close reason holds 123 bytes: a named refusal sends its bare code, any other text is cut on a character."""
    if result.error_code in _NAMED_REFUSAL_CODES:
        return result.error_code
    reason = (result.error_message or "Quota exceeded").encode()[:_CLOSE_REASON_BYTES]
    # The cut can split the last character: drop that partial character, never a whole one.
    return reason.decode(errors="ignore")
