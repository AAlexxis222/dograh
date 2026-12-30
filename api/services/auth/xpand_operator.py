"""Who operates the platform: the one rule every fork-only operator gate asks, and the refusal it answers with.

There is no organization role model yet, so the operator is an XPAND superuser. Real organization roles arrive with
the control plane and change this module alone. Fork-only policy, kept out of the shared auth module (depends.py) so
upstream syncs do not touch it.
"""

from fastapi import HTTPException, Request

from api.db.models import UserModel
from api.errors.knob_refusal import KnobRefusal


def route_refusal(
    status: int, code: str, request: Request, reason: str, hint: str
) -> HTTPException:
    """The refusal of *request* in the shape the operator routes answer with."""
    return HTTPException(
        status_code=status,
        detail=KnobRefusal(
            code=code,
            where=f"{request.method} {request.url.path}",
            reason=reason,
            hint=hint,
        ).as_detail(),
    )


def require_xpand_operator(
    request: Request, user: UserModel, *, code: str, reason: str, hint: str
) -> None:
    """Refuse *request* with a 403 unless *user* is an XPAND operator."""
    if not user.is_superuser:
        raise route_refusal(403, code, request, reason=reason, hint=hint)
