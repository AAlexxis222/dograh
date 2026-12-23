"""Saving a workflow restores the stored secrets its masked configuration stands for."""

from api.services.configuration.masking import mask_workflow_configurations
from api.tests.support.secret_destination import _workflow_client, _workflow_route


def test_the_save_route_stores_the_voicemail_key_a_mask_stands_for():
    stored = {
        "voicemail_detection": {
            "enabled": True,
            "use_workflow_llm": False,
            "provider": "openai",
            "api_key": "sk-real-voicemail-key",
        }
    }
    body = {"workflow_configurations": mask_workflow_configurations(stored)}

    with _workflow_route(stored) as db:
        response = _workflow_client().put("/workflow/33", json=body)

    assert response.status_code == 200, response.text
    saved = db.update_workflow.await_args.kwargs["workflow_configurations"]
    assert saved == stored
