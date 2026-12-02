"""The engine test runner in pipecat_test_utils leaves no stub behind."""

from unittest.mock import AsyncMock, MagicMock, patch

from api.services.workflow import disposition_mapping
from api.tests.pipecat_test_utils import run_engine_test_pipeline


def _registers_handlers() -> MagicMock:
    stand_in = MagicMock()
    stand_in.event_handler = lambda _name: lambda handler: handler
    return stand_in


async def test_engine_runner_removes_its_disposition_stub_after_initialize():
    real_read = disposition_mapping.get_organization_preferences
    read_during_initialize = []
    engine = MagicMock()
    engine.initialize = AsyncMock(
        side_effect=lambda: read_during_initialize.append(
            disposition_mapping.get_organization_preferences
        )
    )

    with patch("api.tests.pipecat_test_utils.run_pipeline_worker", AsyncMock()):
        await run_engine_test_pipeline(_registers_handlers(), engine, _registers_handlers())

    assert read_during_initialize[0] is not real_read
    assert disposition_mapping.get_organization_preferences is real_read
