from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from api.tasks import knowledge_base_processing

ORG_ID = 5


@pytest.fixture
def worker_deps():
    db = SimpleNamespace(
        update_document_status=AsyncMock(),
        replace_chunks_for_document=AsyncMock(),
    )
    # A failed download ends the job early, before any MPS or embedding call.
    storage = SimpleNamespace(adownload_file=AsyncMock(return_value=False))
    with (
        patch.object(knowledge_base_processing, "db_client", db),
        patch.object(knowledge_base_processing, "storage_fs", storage),
    ):
        yield SimpleNamespace(db=db, storage=storage)


async def _run_job(s3_key: str):
    await knowledge_base_processing.process_knowledge_base_document(
        {}, 3, s3_key, ORG_ID, "p1"
    )


async def test_a_job_with_another_orgs_key_downloads_and_stores_nothing(
    worker_deps,
):
    with pytest.raises(PermissionError):
        await _run_job("knowledge_base/7/d1/menu.txt")

    worker_deps.storage.adownload_file.assert_not_awaited()
    worker_deps.db.replace_chunks_for_document.assert_not_awaited()
    assert worker_deps.db.update_document_status.await_args.args[:2] == (
        3,
        "failed",
    )


async def test_a_job_with_its_own_orgs_key_is_downloaded(worker_deps):
    with pytest.raises(Exception, match="Failed to download"):
        await _run_job("knowledge_base/5/d1/menu.txt")

    worker_deps.storage.adownload_file.assert_awaited_once()
    assert (
        worker_deps.storage.adownload_file.await_args.args[0]
        == "knowledge_base/5/d1/menu.txt"
    )
