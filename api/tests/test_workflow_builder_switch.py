"""Dograh's chat builder stays off unless ENABLE_WORKFLOW_BUILDER is set (VOZ-SYNC-R11)."""

import importlib
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.routes.main import router
from api.services.auth.depends import get_user
from api.tasks import arq


def _builder_responses() -> list[tuple[str, int]]:
    """Calls every builder route in the schema as a caller auth turns away."""
    app = FastAPI()
    app.include_router(router)

    def reject():
        raise HTTPException(status_code=401)

    app.dependency_overrides[get_user] = reject
    client = TestClient(app)
    calls = [
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        if path.startswith("/workflow/builder")
        for method in operations
    ]
    # The switch must not drop the routes from the schema: the UI client is
    # generated from it.
    assert len(calls) >= 6
    ids = {"workflow_id": 1, "session_id": uuid4(), "run_id": uuid4()}
    return [
        (
            f"{method} {path}",
            client.request(method, path.format(**ids)).status_code,
        )
        for method, path in calls
    ]


def _worker_jobs() -> set[str]:
    settings = arq.WorkerSettings
    return {
        getattr(job, "name", None) or job.__name__ for job in settings.functions
    } | {job.name.removeprefix("cron:") for job in settings.cron_jobs}


def test_every_builder_route_is_404_by_default():
    assert {code for _, code in _builder_responses()} == {404}, _builder_responses()


def test_builder_routes_reach_auth_when_enabled(workflow_builder_enabled):
    assert {code for _, code in _builder_responses()} == {401}, _builder_responses()


def test_worker_registers_no_builder_job_by_default():
    jobs = _worker_jobs()

    assert not {name for name in jobs if "builder" in name}
    # Added by the same Dograh release, but not part of the builder.
    assert {"sweep_workflow_completions", "finalize_completed_text_chat"} <= jobs


@pytest.fixture
def reload_worker(monkeypatch):
    """The worker reads the switch once, when its module is imported."""
    yield lambda: importlib.reload(arq)
    monkeypatch.undo()
    importlib.reload(arq)


def test_worker_registers_the_builder_jobs_when_enabled(
    workflow_builder_enabled, reload_worker
):
    reload_worker()

    assert {"process_builder_run", "sweep_builder_runs"} <= _worker_jobs()
