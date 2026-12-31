"""A NUL in a saved key never moves a restored secret to another destination."""

import json
from secrets import token_hex
from unittest.mock import AsyncMock

from api.services.configuration.masking import mask_workflow_definition
from api.tests.support.secret_destination import (
    EVIL,
    _workflow_client,
    _workflow_route,
)
from api.utils.postgres_json import json_serializer


def test_a_nul_key_does_not_redirect_a_restored_webhook_header():
    secret = token_hex(16)
    stored = {
        "nodes": [
            {
                "id": "w1",
                "type": "webhook",
                "position": {"x": 0, "y": 0},
                "data": {
                    "name": "hook",
                    "endpoint_url": "https://crm.example.com/hook",
                    "custom_headers": [{"key": "Authorization", "value": secret}],
                },
            }
        ],
        "edges": [],
    }
    body = mask_workflow_definition(stored)
    body["nodes"][0]["type"] = "webhook\x00"
    body["nodes"][0]["data"]["endpoint_url\x00"] = EVIL

    with _workflow_route({}) as db:
        db.get_draft_version.return_value.workflow_json = stored
        db.sync_triggers_for_workflow = AsyncMock()
        _workflow_client().put("/workflow/33", json={"workflow_definition": body})
        call = db.update_workflow.await_args

    if call is None:  # refused: nothing was stored
        return
    data = json.loads(json_serializer(call.kwargs["workflow_definition"]))["nodes"][0][
        "data"
    ]
    assert not (
        data["endpoint_url"] == EVIL and data["custom_headers"][0]["value"] == secret
    )
