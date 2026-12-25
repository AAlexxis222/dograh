"""Gate for the writes of an organization's model catalog: provider connections, named model configurations and the
default one (VOZ-SYNC-R7), and for connecting a Dograh account, which writes a key into it.

Fork-only policy, kept out of the shared auth module (depends.py) like privacy_operator.py. The operator acts on their
selected organization, because these routes name none in the path (VOZ-SYNC-R18).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Request

from api.db.models import UserModel
from api.errors.knob_refusal import KnobRefusal
from api.services.auth.depends import get_user_with_selected_organization


async def get_model_catalog_operator(
    request: Request,
    user: Annotated[UserModel, Depends(get_user_with_selected_organization)],
) -> UserModel:
    """There is no organization role model yet, so the operator is an XPAND superuser, as in privacy_operator.py."""
    if not user.is_superuser:
        raise HTTPException(
            status_code=403,
            detail=KnobRefusal(
                code="model_catalog_forbidden",
                where=f"{request.method} {request.url.path}",
                reason="only XPAND operators change an organization's model catalog: "
                "its provider connections, model configurations and default",
                hint="ask an XPAND operator to make this change",
            ).as_detail(),
        )
    return user
