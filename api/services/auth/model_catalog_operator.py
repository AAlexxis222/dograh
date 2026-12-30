"""Gate for the writes of an organization's model catalog: provider connections, named model configurations and the
default one (VOZ-SYNC-R7), and for connecting a Dograh account, which writes a key into it.

Fork-only policy, kept out of the shared auth module (depends.py) like privacy_operator.py. The operator acts on their
selected organization, because these routes name none in the path (VOZ-SYNC-R18).
"""

from typing import Annotated

from fastapi import Depends, Request

from api.db.models import UserModel
from api.services.auth.depends import get_user_with_selected_organization
from api.services.auth.xpand_operator import require_xpand_operator


async def get_model_catalog_operator(
    request: Request,
    user: Annotated[UserModel, Depends(get_user_with_selected_organization)],
) -> UserModel:
    """The XPAND operator who changes the catalog of their selected organization."""
    require_xpand_operator(
        request,
        user,
        code="model_catalog_forbidden",
        reason="only XPAND operators change an organization's model catalog: "
        "its provider connections, model configurations and default",
        hint="ask an XPAND operator to make this change",
    )
    return user
