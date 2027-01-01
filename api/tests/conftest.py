"""
Shared mock fixtures and workflow helpers for unit tests.

Database setup (test DB creation, migrations, session isolation) lives in
the root api/conftest.py. This module provides lightweight, non-DB fixtures:
- Mock objects (engine, workflow model, workflow run, user config, tools)
- Pre-built WorkflowGraph fixtures for various node topologies
"""

import asyncio
import socket
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, Mock, patch

import pytest
from loguru import logger

from api import constants
from api.services.security.egress_guard import reset_service_resolutions
from api.services.workflow.dto import (
    AgentNodeData,
    EdgeDataDTO,
    EndCallNodeData,
    ExtractionVariableDTO,
    Position,
    ReactFlowDTO,
    RFEdgeDTO,
    RFNodeDTO,
    StartCallNodeData,
    VariableType,
)
from api.services.workflow.workflow_graph import WorkflowGraph

START_CALL_SYSTEM_PROMPT = "Start Call System Prompt"
AGENT_SYSTEM_PROMPT = "Agent Node System Prompt"
END_CALL_SYSTEM_PROMPT = "End Call System Prompt"

# Default workflow definition for mocking database WorkflowModel
DEFAULT_WORKFLOW_DEFINITION = {
    "nodes": [
        {
            "id": "1",
            "type": "startCall",
            "position": {"x": 0, "y": 0},
            "data": {
                "name": "Start",
                "prompt": START_CALL_SYSTEM_PROMPT,
                "is_start": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        },
        {
            "id": "2",
            "type": "endCall",
            "position": {"x": 0, "y": 200},
            "data": {
                "name": "End",
                "prompt": END_CALL_SYSTEM_PROMPT,
                "is_end": True,
                "allow_interrupt": False,
                "add_global_prompt": False,
            },
        },
    ],
    "edges": [
        {
            "id": "1-2",
            "source": "1",
            "target": "2",
            "data": {"label": "End", "condition": "End the call"},
        }
    ],
}


@dataclass
class MockWorkflowModel:
    """Mock database WorkflowModel for testing.

    This mimics the structure of the database WorkflowModel, not the parsed WorkflowGraph.
    Use this when mocking db_client.get_workflow() responses.
    """

    workflow_id: int = 1
    organization_id: int = 1
    workflow_configurations: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MockWorkflowRun:
    """Mock database WorkflowRun for testing.

    Use this when mocking db_client.get_workflow_run() responses.
    """

    is_completed: bool = False
    initial_context: Dict[str, Any] = field(default_factory=dict)
    gathered_context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MockUserConfig:
    """Mock effective model configuration for testing."""

    stt: Optional[Any] = None
    tts: Optional[Any] = None
    llm: Optional[Any] = None
    embeddings: Optional[Any] = None


@dataclass
class MockToolModel:
    """Mock tool model for testing."""

    tool_uuid: str
    name: str
    description: str
    definition: Dict[str, Any]
    category: str = "http_api"


@pytest.fixture
def workflow_builder_enabled(monkeypatch):
    """Switches on Dograh's chat builder, which the fork ships off (VOZ-SYNC-R11)."""
    monkeypatch.setattr(constants, "ENABLE_WORKFLOW_BUILDER", True)


@pytest.fixture
def mock_engine():
    """Create a mock PipecatEngine.

    Binds the real `_get_organization_id` method so the fetch + cache logic
    runs against a patched `db_client.get_organization_id_by_workflow_run_id`
    (returns org_id=1) for the duration of the fixture.
    """
    from api.services.workflow.pipecat_engine import PipecatEngine

    engine = Mock()
    from api.tests.pipecat_test_utils import stub_agent_runtime

    engine.active_agent = stub_agent_runtime()
    engine._workflow_run_id = 1
    engine._call_context_vars = {"customer_name": "John Doe"}
    engine._organization_id = None
    engine._get_organization_id = PipecatEngine._get_organization_id.__get__(engine)
    engine.active_agent.llm = Mock()
    engine.active_agent.llm.register_function = Mock()

    with patch(
        "api.db:db_client.get_organization_id_by_workflow_run_id",
        new_callable=AsyncMock,
        return_value=1,
    ):
        yield engine


class SpeechWorker:
    """A real call pipeline (TTS -> output transport) behind a real engine.

    Speech the engine queues reaches the output transport, which holds its audio
    until the test releases it, so a queued utterance stays pending (and its mute
    held) exactly as long as the test wants. The three helpers below are the
    observable surface of the VOZ-OLA0-F6 regression cases.
    """

    def __init__(self, engine, tts, output, worker):
        self.engine = engine
        self.tts = tts
        self.output = output
        self.worker = worker

    async def is_user_muted(self) -> bool:
        from pipecat.frames.frames import Frame

        return await self.engine.should_mute_user(Frame())

    def last_speech(self):
        return list(self.engine.speech_playback.pending.values())[-1]

    async def finish_playback_of_last_speech(self) -> None:
        speech = self.last_speech()
        self.output.release.set()
        await asyncio.wait_for(speech.wait(), 1)

    async def cancel_last_speech(self) -> None:
        from pipecat.frames.frames import InterruptionFrame

        speech = self.last_speech()
        await self.output.queue_frame(InterruptionFrame())
        await asyncio.wait_for(speech.wait(), 1)


@pytest.fixture
async def mock_engine_with_worker():
    """Yield ``(engine, speech_worker)`` with the engine's speech route running."""
    from types import SimpleNamespace

    from pipecat.frames.frames import EndFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.tests.mock_transport import MockOutputTransport
    from pipecat.tests.mock_tts_service import MockTTSService
    from pipecat.transports.base_transport import TransportParams

    from api.services.pipecat.worker_runner import run_pipeline_worker
    from api.services.workflow.pipecat_engine import PipecatEngine

    class GatedOutput(MockOutputTransport):
        def __init__(self):
            super().__init__(
                params=TransportParams(
                    audio_out_enabled=True,
                    audio_out_sample_rate=16000,
                    audio_out_end_silence_secs=0,
                )
            )
            self.release = asyncio.Event()

        async def write_audio_frame(self, frame):
            await self.release.wait()
            return await super().write_audio_frame(frame)

    class SwitchableTTS(MockTTSService):
        silent = False

        async def run_tts(self, text, context_id):
            if self.silent:
                return
            async for frame in super().run_tts(text, context_id):
                yield frame

    engine = PipecatEngine(workflow=None, call_context_vars={})
    tts = SwitchableTTS(mock_audio_duration_ms=80, frame_delay=0)
    output = GatedOutput()
    worker = PipelineWorker(Pipeline([tts, output]), enable_rtvi=False)
    engine.call_worker = worker
    # Configured speech enters the generation stage, as in a child worker.
    engine.active_agent.worker = SimpleNamespace(queue_frame=tts.queue_frame)
    engine.set_transport_output(output)

    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(*_):
        started.set()

    runner = asyncio.create_task(run_pipeline_worker(worker))
    try:
        await asyncio.wait_for(started.wait(), 3)
        yield engine, SpeechWorker(engine, tts, output, worker)
    finally:
        output.release.set()
        await engine.cleanup()
        if not runner.done():
            await worker.queue_frame(EndFrame())
        await asyncio.wait_for(runner, 3)


@pytest.fixture
def mock_workflow_model():
    """Create a mock WorkflowModel for testing database responses."""
    return MockWorkflowModel()


@pytest.fixture
def mock_workflow_run():
    """Create a mock WorkflowRun for testing database responses."""
    return MockWorkflowRun()


@pytest.fixture
def mock_user_config():
    """Create a mock user configuration for testing."""
    return MockUserConfig()


@pytest.fixture
def sample_tools():
    """Create sample mock tools for testing."""
    return [
        MockToolModel(
            tool_uuid="weather-uuid-123",
            name="Get Weather",
            description="Get current weather for a location",
            definition={
                "schema_version": 1,
                "type": "http_api",
                "config": {
                    "method": "GET",
                    "url": "https://api.weather.com/current",
                    "parameters": [
                        {
                            "name": "location",
                            "type": "string",
                            "description": "City name (e.g., San Francisco, CA)",
                            "required": True,
                        },
                        {
                            "name": "units",
                            "type": "string",
                            "description": "Temperature units: celsius or fahrenheit",
                            "required": False,
                        },
                    ],
                },
            },
        ),
        MockToolModel(
            tool_uuid="booking-uuid-456",
            name="Book Appointment",
            description="Book an appointment for the customer",
            definition={
                "schema_version": 1,
                "type": "http_api",
                "config": {
                    "method": "POST",
                    "url": "https://api.example.com/appointments",
                    "parameters": [
                        {
                            "name": "customer_name",
                            "type": "string",
                            "description": "Customer's full name",
                            "required": True,
                        },
                        {
                            "name": "date",
                            "type": "string",
                            "description": "Appointment date (YYYY-MM-DD)",
                            "required": True,
                        },
                        {
                            "name": "time",
                            "type": "string",
                            "description": "Appointment time (HH:MM)",
                            "required": True,
                        },
                        {
                            "name": "notes",
                            "type": "string",
                            "description": "Additional notes",
                            "required": False,
                        },
                    ],
                },
            },
        ),
        MockToolModel(
            tool_uuid="lookup-uuid-789",
            name="Customer Lookup",
            description="Look up customer information by phone number",
            definition={
                "schema_version": 1,
                "type": "http_api",
                "config": {
                    "method": "GET",
                    "url": "https://api.example.com/customers/lookup",
                    "parameters": [
                        {
                            "name": "phone",
                            "type": "string",
                            "description": "Customer phone number",
                            "required": True,
                        },
                    ],
                },
            },
        ),
    ]


@pytest.fixture
def simple_workflow() -> WorkflowGraph:
    """Create a simple two-node workflow for testing.

    The workflow has:
    - Start node with extraction enabled (extracts user_intent)
    - End node with a prompt
    - One edge connecting them with label "End Call"
    """
    dto = ReactFlowDTO(
        nodes=[
            RFNodeDTO(
                id="start",
                type="startCall",
                position=Position(x=0, y=0),
                data=StartCallNodeData(
                    name="Start Call",
                    prompt=START_CALL_SYSTEM_PROMPT,
                    is_start=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=True,
                    extraction_prompt="Extract user information from the conversation.",
                    extraction_variables=[
                        ExtractionVariableDTO(
                            name="user_intent",
                            type=VariableType.string,
                            prompt="The user's intent or reason for calling",
                        ),
                    ],
                ),
            ),
            RFNodeDTO(
                id="end",
                type="endCall",
                position=Position(x=0, y=200),
                data=EndCallNodeData(
                    name="End Call",
                    prompt=END_CALL_SYSTEM_PROMPT,
                    is_end=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,
                ),
            ),
        ],
        edges=[
            RFEdgeDTO(
                id="start-end",
                source="start",
                target="end",
                data=EdgeDataDTO(
                    label="End Call",
                    condition="When the user says to end the call, end the call",
                ),
            ),
        ],
    )
    return WorkflowGraph(dto)


@pytest.fixture
def three_node_workflow() -> WorkflowGraph:
    """Create a three-node workflow for testing with an intermediate agent node.

    The workflow has:
    - Start node with extraction enabled (extracts greeting_type)
    - Agent node with extraction enabled (extracts user_name)
    - End node (no extraction)

    Edges:
    - Start -> Agent (label: "Collect Info")
    - Agent -> End (label: "End Call")
    """
    dto = ReactFlowDTO(
        nodes=[
            RFNodeDTO(
                id="start",
                type="startCall",
                position=Position(x=0, y=0),
                data=StartCallNodeData(
                    name="Start Call",
                    prompt=START_CALL_SYSTEM_PROMPT,
                    is_start=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=True,
                    extraction_prompt="Extract greeting information from the conversation.",
                    extraction_variables=[
                        ExtractionVariableDTO(
                            name="greeting_type",
                            type=VariableType.string,
                            prompt="The type of greeting used",
                        ),
                    ],
                ),
            ),
            RFNodeDTO(
                id="agent",
                type="agentNode",
                position=Position(x=0, y=200),
                data=AgentNodeData(
                    name="Collect Info",
                    prompt=AGENT_SYSTEM_PROMPT,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=True,
                    extraction_prompt="Extract user details from the conversation.",
                    extraction_variables=[
                        ExtractionVariableDTO(
                            name="user_name",
                            type=VariableType.string,
                            prompt="The user's name",
                        ),
                    ],
                ),
            ),
            RFNodeDTO(
                id="end",
                type="endCall",
                position=Position(x=0, y=400),
                data=EndCallNodeData(
                    name="End Call",
                    prompt=END_CALL_SYSTEM_PROMPT,
                    is_end=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,
                ),
            ),
        ],
        edges=[
            RFEdgeDTO(
                id="start-agent",
                source="start",
                target="agent",
                data=EdgeDataDTO(
                    label="Collect Info",
                    condition="When user has been greeted, proceed to collect information",
                ),
            ),
            RFEdgeDTO(
                id="agent-end",
                source="agent",
                target="end",
                data=EdgeDataDTO(
                    label="End Call",
                    condition="When information collection is complete, end the call",
                ),
            ),
        ],
    )
    return WorkflowGraph(dto)


@pytest.fixture
def three_node_workflow_extraction_start_only() -> WorkflowGraph:
    """Create a three-node workflow with extraction enabled ONLY on start node.

    This fixture is specifically for testing that variable extraction is triggered
    for the correct node during transitions. The agent node has extraction disabled
    to verify extraction happens for the SOURCE node, not the TARGET node.

    The workflow has:
    - Start node with extraction enabled (extracts user_name)
    - Agent node with extraction DISABLED
    - End node (no extraction)
    """
    dto = ReactFlowDTO(
        nodes=[
            RFNodeDTO(
                id="start",
                type="startCall",
                position=Position(x=0, y=0),
                data=StartCallNodeData(
                    name="Start Call",
                    prompt=START_CALL_SYSTEM_PROMPT,
                    is_start=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=True,
                    extraction_prompt="Extract the user's name from the conversation.",
                    extraction_variables=[
                        ExtractionVariableDTO(
                            name="user_name",
                            type=VariableType.string,
                            prompt="The name the user provided",
                        ),
                    ],
                ),
            ),
            RFNodeDTO(
                id="agent",
                type="agentNode",
                position=Position(x=0, y=200),
                data=AgentNodeData(
                    name="Collect Info",
                    prompt=AGENT_SYSTEM_PROMPT,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,  # Explicitly disabled for testing
                ),
            ),
            RFNodeDTO(
                id="end",
                type="endCall",
                position=Position(x=0, y=400),
                data=EndCallNodeData(
                    name="End Call",
                    prompt=END_CALL_SYSTEM_PROMPT,
                    is_end=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,
                ),
            ),
        ],
        edges=[
            RFEdgeDTO(
                id="start-agent",
                source="start",
                target="agent",
                data=EdgeDataDTO(
                    label="Collect Info",
                    condition="When user has been greeted, proceed to collect information",
                ),
            ),
            RFEdgeDTO(
                id="agent-end",
                source="agent",
                target="end",
                data=EdgeDataDTO(
                    label="End Call",
                    condition="When information collection is complete, end the call",
                ),
            ),
        ],
    )
    return WorkflowGraph(dto)


@pytest.fixture
def three_node_workflow_no_variable_extraction() -> WorkflowGraph:
    """Create a three-node workflow without variable extraction

    The workflow has:
    - Start node with extraction DISABLED
    - Agent node with extraction DISABLED
    - End node (no extraction)
    """
    dto = ReactFlowDTO(
        nodes=[
            RFNodeDTO(
                id="start",
                type="startCall",
                position=Position(x=0, y=0),
                data=StartCallNodeData(
                    name="Start Call",
                    prompt=START_CALL_SYSTEM_PROMPT,
                    is_start=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,
                ),
            ),
            RFNodeDTO(
                id="agent",
                type="agentNode",
                position=Position(x=0, y=200),
                data=AgentNodeData(
                    name="Collect Info",
                    prompt=AGENT_SYSTEM_PROMPT,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,  # Explicitly disabled for testing
                ),
            ),
            RFNodeDTO(
                id="end",
                type="endCall",
                position=Position(x=0, y=400),
                data=EndCallNodeData(
                    name="End Call",
                    prompt=END_CALL_SYSTEM_PROMPT,
                    is_end=True,
                    allow_interrupt=False,
                    add_global_prompt=False,
                    extraction_enabled=False,
                ),
            ),
        ],
        edges=[
            RFEdgeDTO(
                id="start-agent",
                source="start",
                target="agent",
                data=EdgeDataDTO(
                    label="Collect Info",
                    condition="When user has been greeted, proceed to collect information",
                ),
            ),
            RFEdgeDTO(
                id="agent-end",
                source="agent",
                target="end",
                data=EdgeDataDTO(
                    label="End Call",
                    condition="When information collection is complete, end the call",
                ),
            ),
        ],
    )
    return WorkflowGraph(dto)


@pytest.fixture
def no_disposition_mapping():
    """Stub the organization-preferences read behind `mapped_call_disposition`.

    Tests that mock `db_client` do so per module, which the disposition
    mapping's own import of it never sees -- so without this it reaches for a
    real database. Default preferences mean "this organization has no mapping",
    under which every disposition passes through untranslated: the behaviour
    these tests were written against.
    """
    from api.tests.pipecat_test_utils import stub_no_disposition_mapping

    with stub_no_disposition_mapping() as stub:
        yield stub


def mock_configuration_cascade(mock_db, organization_id: int = 11) -> None:
    """Run creation resolves the configuration cascade; route tests that own
    neither layer point the definition lookup at an empty document owned by the
    test organization, and leave the organization defaults empty."""
    mock_db.get_definition_configurations_with_owner = AsyncMock(
        return_value=({}, organization_id)
    )
    mock_db.get_configuration_value = AsyncMock(return_value={})


class FakeRedisClock:
    """A test-only clock key the slot scripts read instead of Redis TIME
    (``SlotStore(test_clock=clock.key)``); starts at Redis's own TIME."""

    def __init__(self, client, key: str, now: float):
        self.client, self.key, self.now = client, key, now

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        await self.client.set(self.key, repr(self.now))


@pytest.fixture
async def redis_client():
    """A real Redis client (REDIS_URL) for the call-concurrency slot tests."""
    import redis.asyncio as aioredis

    from api.constants import REDIS_URL

    client = aioredis.from_url(REDIS_URL, decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
async def fake_redis_clock(redis_client):
    import uuid

    seconds, micros = await redis_client.time()
    clock = FakeRedisClock(
        redis_client, f"test_clock:{uuid.uuid4().hex}", seconds + micros / 1e6
    )
    await clock.advance(0)
    yield clock
    await redis_client.delete(clock.key)


@pytest.fixture
def warnings():
    """The messages logged at WARNING or above during the test."""
    records = []
    sink = logger.add(lambda m: records.append(m.record["message"]), level="WARNING")
    yield records
    logger.remove(sink)


# --- egress URL guard (test_tool_url_guard.py, test_service_url_guard.py opt in) ---

# The address every name resolves to under public_dns; the guard tests assert on the same literal.
EGRESS_PUBLIC_IP = "93.184.216.34"


@pytest.fixture
def public_dns(monkeypatch):
    """No real DNS: every name resolves to one public address unless the test says otherwise."""
    reset_service_resolutions()  # answers cached under another resolver must not leak in
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda *a, **k: [(socket.AF_INET, 1, 6, "", (EGRESS_PUBLIC_IP, 443))],
    )


@pytest.fixture
def enforced(monkeypatch):
    """The cell's setting: URL_GUARD_ENFORCE=true with DEPLOYMENT_MODE=oss.

    DEPLOYMENT_MODE is patched where url_security reads it (api.constants binds it at import), not set in the env.
    """
    monkeypatch.setenv("URL_GUARD_ENFORCE", "true")
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    reset_service_resolutions()
    yield
    reset_service_resolutions()


@pytest.fixture
def no_operator_allowlist(monkeypatch):
    """No PBX allowlist from the environment: a test that needs one sets it."""
    monkeypatch.delenv("URL_GUARD_PBX_ALLOWLIST", raising=False)
    reset_service_resolutions()
