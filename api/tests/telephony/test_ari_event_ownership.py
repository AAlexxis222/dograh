"""An ARI event acts only on a call, channel or transfer of the PBX that sent it.

Two clients, each with its own Asterisk, share one Redis and one database. The
events go in as JSON, through the same entry point the websocket uses.
"""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import redis.asyncio as aioredis
from loguru import logger

import api.db
from api.services.telephony import ari_manager, call_transfer_manager, factory
from api.services.telephony.providers.ari import (
    channel_registry,
    strategies,
    transport,
)
from api.services.telephony.providers.ari import provider as provider_module
from api.services.telephony.transfer_event_protocol import (
    TransferContext,
    TransferEventType,
)
from api.tests.test_run_model_snapshot_db import snapshot_db as snapshot_db_fixture

stored_run = snapshot_db_fixture

CALLER = "+34600111222"
SECRET = "pbx-password"
# What Asterisk itself calls a channel: epoch.sequence, unique in one PBX only.
SAME_ID = "1767261600.42"
SAME_DESTINATION_ID = "1767261600.43"


class FakeRedis:
    def __init__(self):
        self.store = {}

    async def set(self, key, value, *, ex=None, nx=False):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    async def setex(self, key, ttl, value):
        self.store[key] = str(value)

    async def get(self, key):
        return self.store.get(key)

    async def getdel(self, key):
        return self.store.pop(key, None)

    async def exists(self, key):
        return int(key in self.store)

    async def delete(self, *keys):
        return sum(self.store.pop(key, None) is not None for key in keys)

    async def publish(self, channel, message):
        return 0

    async def aclose(self):
        pass


class FakeDb:
    def __init__(self):
        self.runs = {}
        self.configs = {}

    def add_run(self, run_id, org, config, call_type="inbound", **gathered):
        self.runs[run_id] = SimpleNamespace(
            id=run_id,
            organization_id=org,
            workflow_id=org * 100,
            mode="ari",
            call_type=call_type,
            initial_context={"telephony_configuration_id": config},
            gathered_context=gathered,
            state="initialized",
            is_completed=False,
        )
        return self.runs[run_id]

    async def get_workflow_run(self, run_id, user_id=None, organization_id=None):
        run = self.runs.get(run_id)
        if run and organization_id and run.organization_id != organization_id:
            return None
        return deepcopy(run)

    async def get_workflow_run_by_id(self, run_id):
        return deepcopy(self.runs.get(run_id))

    async def update_workflow_run(self, run_id, gathered_context=None, **_):
        self.runs[run_id].gathered_context.update(gathered_context or {})

    async def create_workflow_run(self, *, organization_id, initial_context, **fields):
        return self.add_run(
            1000 + len(self.runs),
            organization_id,
            initial_context["telephony_configuration_id"],
            **fields["gathered_context"],
        )

    async def find_active_phone_number_for_inbound(self, org, number, provider):
        return SimpleNamespace(
            telephony_configuration_id=self.configs[org].id,
            inbound_workflow_id=org * 100,
            address=number,
        )

    async def get_workflow(self, workflow_id, organization_id):
        return SimpleNamespace(id=workflow_id, user_id=1)

    async def get_telephony_configuration_for_org(self, config_id, org, active_only):
        return self.configs[org]

    async def get_default_telephony_configuration(self, org, active_only):
        return self.configs[org]

    async def list_active_normalized_addresses_for_config(self, config_id):
        return []

    async def get_default_caller_id(self, config_id):
        return None


class Pbx:
    """One client's Asterisk: the connection to it, and what it was asked to do."""

    def __init__(self, world, org, config):
        self.world, self.org, self.config = world, org, config
        self.endpoint = f"http://pbx-{org}.test:8088"
        self.media, self.bridged, self.hung_up, self.bridges_deleted = [], [], [], []
        self.swaps = []
        # A PBX may answer a request with any channel id it likes.
        self.media_answer = self.dial_answer = None
        self.dialed = None
        world.db.configs[org] = SimpleNamespace(
            id=config,
            provider="ari",
            inactive=False,
            credentials={
                "ari_endpoint": self.endpoint,
                "app_name": "dograh",
                "app_password": SECRET,
            },
        )
        self.connect()

    def connect(self):
        """Also what a restart of the manager does: nothing in memory survives."""
        self.conn = ari_manager.ARIConnection(
            self.org, self.config, self.endpoint, "dograh", SECRET, "dograh_ws"
        )
        self.conn._redis_client = self.world.redis
        self.conn._call_transfer_manager = self.world.transfers
        self.conn._ari_request = self._ari_request
        self.conn._delete_channel = AsyncMock(side_effect=self.hung_up.append)
        self.conn._delete_bridge = AsyncMock(side_effect=self.bridges_deleted.append)

    async def _ari_request(self, method, path, params=None):
        if path == "/channels/externalMedia":
            self.media.append(params["channelId"])
            return {"id": self.media_answer or params["channelId"]}
        if path == "/bridges":
            return {"id": f"bridge-of-{self.org}"}
        if path.endswith("/addChannel"):
            self.bridged.append(params["channel"])
        return {}

    async def send(self, event_type, channel_id, *, state="Up", args=(), **fields):
        await self.conn._handle_event(
            json.dumps(
                {
                    "type": event_type,
                    "channel": {
                        "id": channel_id,
                        "state": state,
                        "caller": {"number": CALLER},
                        "dialplan": {"exten": "1001"},
                    },
                    "args": list(args),
                    **fields,
                }
            )
        )
        while pending := asyncio.all_tasks() - {asyncio.current_task()}:
            await asyncio.gather(*pending)

    async def call_arrives(self, channel_id):
        """An inbound call, answered and bridged to its media. Returns its run."""
        known = set(self.world.db.runs)
        await self.send("StasisStart", channel_id, state="Ring")
        (run_id,) = set(self.world.db.runs) - known
        await self.send("StasisStart", self.media[-1])
        return self.world.db.runs[run_id]

    async def call_dialed(self, run_id):
        """An outbound call, as the API registers it. Returns its channel id."""
        channel_id = f"dograh-call-{run_id:08d}-aaaa-4bbb-8ccc-dddddddddddd"
        await channel_registry.register_channel(channel_id, run_id)
        return channel_id

    async def answered(self, channel_id, run_id):
        workflow_id = self.world.db.runs[run_id].workflow_id
        await self.send(
            "StasisStart",
            channel_id,
            args=[f"workflow_run_id={run_id}", f"workflow_id={workflow_id}"],
        )

    def provider(self):
        return provider_module.ARIProvider(
            {
                "ari_endpoint": self.endpoint,
                "app_name": "dograh",
                "app_password": SECRET,
            }
        )

    async def transfers_call(self, run, transfer_id):
        """What the transfer tool does up to waiting for the answer.

        Returns the channel the PBX dialed, as its events will name it.
        """
        context = TransferContext(
            transfer_id=transfer_id,
            call_sid=None,
            target_number="1002",
            tool_uuid="tool",
            original_call_sid=run.gathered_context["call_id"],
            conference_name="conference",
            initiated_at=time.time(),
            workflow_run_id=run.id,
        )
        await self.world.transfers.store_transfer_context(context)
        dialed = await self.provider().transfer_call("1002", transfer_id, "conference")
        context.call_sid = dialed["call_sid"]
        await self.world.transfers.store_transfer_context(context)
        return self.dialed

    async def strategies_for(self, run, *, adapter=None):
        """The transfer and hangup strategies the media pipeline of a run gets."""
        self.world.monkeypatch.setattr(transport, "create_adapter", lambda _: adapter)
        serializer = MagicMock()
        self.world.monkeypatch.setattr(transport, "AsteriskFrameSerializer", serializer)
        await transport.create_transport(
            MagicMock(),
            run.id,
            MagicMock(),
            self.org,
            telephony_configuration_id=run.initial_context[
                "telephony_configuration_id"
            ],
            channel_id=run.gathered_context["call_id"],
        )
        built = serializer.call_args.kwargs
        return built["transfer_strategy"], built["hangup_strategy"]

    def call_context(self, run):
        return {
            "channel_id": run.gathered_context["call_id"],
            "ari_endpoint": self.endpoint,
            "app_name": "dograh",
            "app_password": SECRET,
        }


@pytest.fixture
def world(monkeypatch):
    w = SimpleNamespace(
        monkeypatch=monkeypatch, redis=FakeRedis(), db=FakeDb(), released=[], log=[]
    )
    w.processed = []
    w.transfers = call_transfer_manager.CallTransferManager(redis_client=w.redis)

    async def release(run_id):
        w.released.append(run_id)
        return True

    @asynccontextmanager
    async def answer(pbx, method, url, params=None, auth=None):
        status, body = 200, {}
        if method == "post" and url.endswith("/ari/channels"):
            # Asterisk names the channel itself unless it is given a name.
            pbx.dialed = params.get("channelId", SAME_DESTINATION_ID)
            body = {"id": pbx.dial_answer or pbx.dialed, "state": "Down"}
        elif method == "post":
            pbx.swaps.append((url.rsplit("/", 2)[-2], params["channel"]))
        elif method == "get":
            status = 404
        yield SimpleNamespace(
            status=status, text=AsyncMock(return_value=json.dumps(body))
        )

    async def ari_session(endpoint):
        pbx = next(p for p in (w.a, w.b) if p.endpoint == endpoint)
        session = MagicMock()
        session.__aenter__.return_value = session
        for method in ("get", "post", "delete"):
            getattr(session, method).side_effect = lambda url, method=method, **kwargs: (
                answer(pbx, method, url, **kwargs)
            )
        return session

    for module in (ari_manager, factory, api.db):
        monkeypatch.setattr(module, "db_client", w.db)
    for module in (strategies, provider_module):
        monkeypatch.setattr(module, "ari_session", ari_session)
    monkeypatch.setattr(channel_registry, "_redis_client", w.redis)
    monkeypatch.setattr(call_transfer_manager, "_call_transfer_manager", w.transfers)
    monkeypatch.setattr(aioredis, "from_url", lambda *_, **__: w.redis)
    monkeypatch.setattr(transport, "FastAPIWebsocketTransport", MagicMock())
    monkeypatch.setattr(transport, "FastAPIWebsocketParams", MagicMock())
    monkeypatch.setattr(transport, "build_audio_out_mixer", AsyncMock())
    monkeypatch.setattr(transport, "realtime_param_overrides", lambda *_, **__: {})
    monkeypatch.setattr(
        ari_manager,
        "call_concurrency",
        SimpleNamespace(
            acquire_org_slot=AsyncMock(),
            bind_workflow_run=AsyncMock(),
            unregister_active_call=release,
            release_workflow_run_slot=release,
        ),
    )
    monkeypatch.setattr(
        ari_manager,
        "prepare_workflow_run_inputs",
        AsyncMock(
            return_value=SimpleNamespace(definition_id=1, effective_configurations={})
        ),
    )
    monkeypatch.setattr(
        ari_manager,
        "authorize_workflow_run_start",
        AsyncMock(return_value=SimpleNamespace(has_quota=True)),
    )
    monkeypatch.setattr(
        ari_manager,
        "_process_status_update",
        AsyncMock(side_effect=lambda run_id, _: w.processed.append(run_id)),
    )
    sink = logger.add(
        lambda line: w.log.append(str(line)), level="INFO", format="{message}"
    )
    w.a, w.b = Pbx(w, 1, 10), Pbx(w, 2, 20)
    yield w
    logger.remove(sink)


def refusals(world):
    return [line for line in world.log if "Refused" in line]


async def outcome(world, transfer_id):
    result = await world.transfers.get_transfer_result(transfer_id)
    return result and (result.type, result.transfer_call_sid)


# ---------------------------------------------------------------------------
# A's PBX names something of B's: B's state does not change
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [20, None])
async def test_a_start_event_cannot_take_another_client_s_run(world, config):
    run = world.db.add_run(7, 2, config, "outbound")
    channel_id = await world.b.call_dialed(7)
    before = dict(world.redis.store)

    await world.a.answered("a-channel", 7)

    assert run.gathered_context == {}
    assert world.a.media == []
    assert world.redis.store == before
    # B's call still connects.
    await world.b.answered(channel_id, 7)
    assert run.gathered_context["call_id"] == channel_id


@pytest.mark.asyncio
async def test_a_start_event_with_a_run_that_is_not_a_number_is_refused(world):
    await world.a.send(
        "StasisStart", "a-channel", args=["workflow_run_id=seven", "workflow_id=1"]
    )
    assert world.a.media == []
    assert len(refusals(world)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["inbound", "outbound"])
@pytest.mark.parametrize("event", ["StasisEnd", "ChannelDestroyed"])
async def test_the_end_of_a_channel_cannot_end_another_client_s_call(
    world, direction, event
):
    if direction == "inbound":
        run = await world.b.call_arrives(SAME_ID)
    else:
        run = world.db.add_run(7, 2, 20, "outbound")
        channel_id = await world.b.call_dialed(7)
        await world.b.answered(channel_id, 7)
        await world.b.send("StasisStart", world.b.media[-1])
    channel_id = run.gathered_context["call_id"]
    before = deepcopy(run), dict(world.redis.store)

    await world.a.send(event, channel_id, cause=16, cause_txt="Normal Clearing")

    assert (run, world.redis.store) == before
    assert world.released == []
    # B's own hangup still ends it, media channel and bridge included.
    await world.b.send("StasisEnd", channel_id)
    assert world.released == [run.id]
    assert world.b.bridges_deleted == ["bridge-of-2"]
    assert world.b.hung_up == [world.b.media[-1]]


@pytest.mark.asyncio
async def test_a_call_not_answered_yet_cannot_be_ended_by_another_client(world):
    run = world.db.add_run(7, 2, 20, "outbound")
    channel_id = await world.b.call_dialed(7)

    await world.a.send("StasisEnd", channel_id)
    await world.a.send("ChannelDestroyed", channel_id, cause=17, cause_txt="Busy")

    assert world.released == []
    assert run.gathered_context == {}
    assert world.redis.store[f"ari:channel:{channel_id}"] == "7"


@pytest.mark.asyncio
async def test_a_start_event_cannot_take_another_client_s_media_channel(world):
    await world.b.send("StasisStart", SAME_ID, state="Ring")
    media = world.b.media[-1]

    await world.a.send("StasisStart", media)

    assert world.a.bridged == []
    await world.b.send("StasisStart", media)
    assert world.b.bridged == [f"{SAME_ID},{media}"]


@pytest.mark.asyncio
async def test_a_pbx_cannot_mark_another_client_s_channel_as_media(world):
    """A's Asterisk answers the media request with the id B's next call will have."""
    world.a.media_answer = SAME_ID
    await world.a.send("StasisStart", "a-channel", state="Ring")

    run = await world.b.call_arrives(SAME_ID)

    assert run.gathered_context["bridge_id"] == "bridge-of-2"


@pytest.mark.asyncio
async def test_a_transfer_cannot_be_answered_by_another_client(world):
    run = await world.b.call_arrives("b-caller")
    destination = await world.b.transfers_call(run, "transfer-b")
    before = dict(world.redis.store)

    await world.a.send("StasisStart", "a-channel", args=["transfer", "transfer-b"])

    assert await outcome(world, "transfer-b") is None
    assert world.redis.store == before
    await world.b.send("StasisStart", destination, args=["transfer", "transfer-b"])
    answered = (TransferEventType.DESTINATION_ANSWERED, destination)
    assert await outcome(world, "transfer-b") == answered


@pytest.mark.asyncio
async def test_a_transfer_cannot_be_failed_by_another_client(world):
    run = await world.b.call_arrives("b-caller")
    destination = await world.b.transfers_call(run, "transfer-b")

    await world.a.send("ChannelDestroyed", destination, cause=17, cause_txt="Busy")

    assert await outcome(world, "transfer-b") is None
    await world.b.send("ChannelDestroyed", destination, cause=17, cause_txt="Busy")
    failed = (TransferEventType.TRANSFER_FAILED, destination)
    assert await outcome(world, "transfer-b") == failed


@pytest.mark.asyncio
async def test_an_own_transfer_cannot_claim_another_client_s_destination(world):
    run_a = await world.a.call_arrives("a-caller")
    run_b = await world.b.call_arrives("b-caller")
    await world.a.transfers_call(run_a, "transfer-a")
    destination = await world.b.transfers_call(run_b, "transfer-b")

    await world.a.send("StasisStart", destination, args=["transfer", "transfer-a"])

    await world.b.send("ChannelDestroyed", destination, cause=17, cause_txt="Busy")
    failed = (TransferEventType.TRANSFER_FAILED, destination)
    assert await outcome(world, "transfer-b") == failed


@pytest.mark.asyncio
async def test_a_pbx_cannot_answer_a_transfer_with_another_client_s_channel(world):
    world.db.add_run(7, 2, 20, "outbound")
    victim = await world.b.call_dialed(7)
    run = await world.a.call_arrives("a-caller")
    world.a.dial_answer = victim

    await world.a.transfers_call(run, "transfer-a")
    transfer, _ = await world.a.strategies_for(run)
    assert await transfer.execute_transfer(world.a.call_context(run)) is True

    assert f"ari:transfer_channel:{victim}" not in world.redis.store
    assert world.redis.store[f"ari:channel:{victim}"] == "7"


@pytest.mark.asyncio
async def test_an_own_call_that_names_another_client_s_channel_leaves_it_alone(world):
    """The channel ids kept in a run are only as good as the PBX that sent them."""
    run_b = world.db.add_run(7, 2, 20, "outbound")
    victim = await world.b.call_dialed(7)
    run_a = world.db.add_run(8, 1, 10, "outbound")

    await world.a.answered(victim, 8)
    await world.a.send("StasisEnd", victim)

    assert world.released == [run_a.id]
    await world.b.send("ChannelDestroyed", victim, cause=17, cause_txt="Busy")
    assert world.processed == [run_b.id]


@pytest.mark.asyncio
async def test_the_database_itself_keeps_another_client_s_run_out(world, stored_run):
    client, organization_id, run_id = stored_run
    await client.update_workflow_run(run_id, gathered_context={"call_id": SAME_ID})
    world.monkeypatch.setattr(ari_manager, "db_client", client)
    world.a.conn.organization_id = organization_id + 1000000

    await world.a.conn._handle_stasis_end(SAME_ID, str(run_id))
    assert world.released == world.a.hung_up == []

    world.a.conn.organization_id = organization_id
    await world.a.conn._handle_stasis_end(SAME_ID, str(run_id))
    assert world.released == [run_id]


@pytest.mark.asyncio
async def test_a_pipeline_acts_only_on_a_run_of_its_organization(world):
    run_b = await world.b.call_arrives(SAME_ID)
    await world.b.transfers_call(run_b, "transfer-b")

    transfer, _ = await world.a.strategies_for(run_b)

    assert await transfer.execute_transfer(world.a.call_context(run_b)) is False
    assert world.a.swaps == []
    assert "transfer_state" not in run_b.gathered_context


@pytest.mark.asyncio
async def test_a_refusal_is_logged_without_numbers_or_secrets(world):
    world.db.add_run(7, 2, 20, "outbound")
    await world.a.answered("a-channel", 7)

    (line,) = refusals(world)
    assert "org=1" in line and "config=10" in line and "run 7" in line
    assert CALLER not in "".join(world.log)
    assert SECRET not in "".join(world.log)


# ---------------------------------------------------------------------------
# Two PBXs use the same channel id, both calls alive, no bad intent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["a", "b"])
async def test_the_same_inbound_channel_id_on_two_pbxs(world, first):
    run_a = await world.a.call_arrives(SAME_ID)
    run_b = await world.b.call_arrives(SAME_ID)
    pbxs = {"a": (world.a, run_a), "b": (world.b, run_b)}
    pbx, run = pbxs.pop(first)
    ((other, other_run),) = pbxs.values()
    untouched = deepcopy(other_run)
    # An id a PBX sent is never written where another PBX looks.
    own = ("ari:config:10:", "ari:config:20:")
    assert all(key.startswith(own) for key in world.redis.store)

    await pbx.send("StasisEnd", SAME_ID)
    await pbx.send("ChannelDestroyed", SAME_ID, cause=16, cause_txt="Normal Clearing")

    assert world.released == [run.id]
    assert pbx.hung_up == [run.gathered_context["ext_channel_id"]]
    assert other_run == untouched
    assert (other.hung_up, other.bridges_deleted) == ([], [])

    await other.send("StasisEnd", SAME_ID)
    assert world.released == [run.id, other_run.id]
    assert other.hung_up == [other_run.gathered_context["ext_channel_id"]]
    assert world.redis.store == {}
    assert refusals(world) == []


@pytest.mark.asyncio
async def test_the_same_caller_channel_id_transfers_on_two_pbxs(world):
    run_a = await world.a.call_arrives(SAME_ID)
    run_b = await world.b.call_arrives(SAME_ID)
    destination_a = await world.a.transfers_call(run_a, "transfer-a")
    destination_b = await world.b.transfers_call(run_b, "transfer-b")

    for pbx, run, destination in (
        (world.a, run_a, destination_a),
        (world.b, run_b, destination_b),
    ):
        transfer, _ = await pbx.strategies_for(run)
        assert await transfer.execute_transfer(pbx.call_context(run)) is True
        media = run.gathered_context["ext_channel_id"]
        bridge = f"bridge-of-{pbx.org}"
        assert pbx.swaps == [(bridge, destination), (bridge, media)]
        assert run.gathered_context["transfer_destination_channel_id"] == destination


@pytest.mark.asyncio
async def test_two_pbxs_dial_a_transfer_at_once_and_each_fails_its_own(world):
    destinations = {}
    for pbx, transfer_id in ((world.a, "transfer-a"), (world.b, "transfer-b")):
        run = await pbx.call_arrives(SAME_ID)
        destinations[pbx.org] = await pbx.transfers_call(run, transfer_id)

    await world.a.send("ChannelDestroyed", destinations[1], cause=17, cause_txt="Busy")
    failed = (TransferEventType.TRANSFER_FAILED, destinations[1])
    assert await outcome(world, "transfer-a") == failed
    assert await outcome(world, "transfer-b") is None

    await world.b.send("ChannelDestroyed", destinations[2], cause=17, cause_txt="Busy")
    failed = (TransferEventType.TRANSFER_FAILED, destinations[2])
    assert await outcome(world, "transfer-b") == failed


@pytest.mark.asyncio
async def test_the_same_caller_channel_id_hangs_up_its_own_external_pbx_call(world):
    runs = [await pbx.call_arrives(SAME_ID) for pbx in (world.a, world.b)]
    for run in runs:
        run.initial_context["external_pbx_call"] = {"lead_id": str(run.id)}
    for pbx, run in zip((world.a, world.b), runs):
        adapter = SimpleNamespace(
            type="vicidial",
            hangup_bye_wait_seconds=1.0,
            hangup=AsyncMock(return_value=SimpleNamespace(ok=True)),
        )
        _, hangup = await pbx.strategies_for(run, adapter=adapter)
        assert await hangup.execute_hangup(pbx.call_context(run)) is True
        adapter.hangup.assert_awaited_once_with({"lead_id": str(run.id)})


# ---------------------------------------------------------------------------
# The calls that have to keep working
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [10, "10", None])
async def test_an_outbound_call_connects_and_ends(world, config):
    """Older runs carry no configuration, and a trigger may have sent it as text."""
    run = world.db.add_run(7, 1, config, "outbound")
    channel_id = await world.a.call_dialed(7)

    await world.a.answered(channel_id, 7)
    await world.a.send("StasisStart", world.a.media[-1])
    assert world.a.bridged == [f"{channel_id},{world.a.media[-1]}"]
    await world.a.send("StasisEnd", channel_id)
    await world.a.send("ChannelDestroyed", channel_id, cause=16, cause_txt="Normal")

    assert world.released == [7]
    assert world.a.hung_up == [run.gathered_context["ext_channel_id"]]
    assert refusals(world) == []
    assert not [k for k in world.redis.store if "dograh-call" in k]


@pytest.mark.asyncio
async def test_a_transfer_from_the_answer_to_the_last_hangup(world):
    run = await world.a.call_arrives(SAME_ID)
    destination = await world.a.transfers_call(run, "transfer-a")
    await world.a.send("StasisStart", destination, args=["transfer", "transfer-a"])
    answered = (TransferEventType.DESTINATION_ANSWERED, destination)
    assert await outcome(world, "transfer-a") == answered

    transfer, _ = await world.a.strategies_for(run)
    assert await transfer.execute_transfer(world.a.call_context(run)) is True
    # From here the destination is a leg of the call, no longer a dial to report.
    left = [k for k in world.redis.store if k.startswith(("transfer:", "ari:transfer"))]
    assert left == ["transfer:result:transfer-a"]
    assert not [k for k in world.redis.store if "transfer_channel" in k]
    # The previous version of the API does not know this key and leaves it.
    await world.a.conn._set_transfer_channel_mapping(destination, "transfer-a")
    await world.a.send("StasisEnd", run.gathered_context["ext_channel_id"])
    assert run.gathered_context["transfer_state"] == "complete"
    assert world.a.hung_up == []

    await world.a.send("StasisEnd", destination)
    assert run.gathered_context["transfer_state"] == "terminated"
    assert world.a.hung_up == [SAME_ID]
    assert list(world.redis.store) == ["transfer:result:transfer-a"]
    assert refusals(world) == []


@pytest.mark.asyncio
async def test_an_outbound_run_without_a_configuration_can_be_transferred(world):
    run = world.db.add_run(7, 1, None, "outbound")
    await world.a.answered(await world.a.call_dialed(7), 7)
    await world.a.send("StasisStart", world.a.media[-1])
    destination = await world.a.transfers_call(run, "transfer-a")

    transfer, _ = await world.a.strategies_for(run)
    assert await transfer.execute_transfer(world.a.call_context(run)) is True
    assert world.a.swaps[0] == ("bridge-of-1", destination)


@pytest.mark.asyncio
async def test_a_second_transfer_of_the_same_call_uses_its_own_destination(world):
    run = await world.a.call_arrives(SAME_ID)
    busy = await world.a.transfers_call(run, "transfer-1")
    await world.a.send("ChannelDestroyed", busy, cause=17, cause_txt="Busy")
    destination = await world.a.transfers_call(run, "transfer-2")

    transfer, _ = await world.a.strategies_for(run)
    assert await transfer.execute_transfer(world.a.call_context(run)) is True
    assert world.a.swaps[0] == ("bridge-of-1", destination)


@pytest.mark.asyncio
async def test_a_call_survives_a_reconnection_to_its_pbx(world):
    await world.a.send("StasisStart", SAME_ID, state="Ring")
    media = world.a.media[-1]

    world.a.connect()
    await world.a.send("StasisStart", media)
    assert world.a.bridged == [f"{SAME_ID},{media}"]
    world.a.connect()
    await world.a.send("StasisEnd", SAME_ID)

    assert world.a.hung_up == [media]
    assert len(world.released) == 1


# ---------------------------------------------------------------------------
# A deploy: keys written by the previous version, and keys it has to read
# ---------------------------------------------------------------------------


def previous_version_call(world, pbx, run_id):
    """Redis and database as the previous version leaves them in mid call."""
    media = f"dograh-ext-{run_id:08d}-aaaa-4bbb-8ccc-dddddddddddd"
    run = world.db.add_run(
        run_id, pbx.org, pbx.config, call_id=SAME_ID, ext_channel_id=media
    )
    world.redis.store |= {
        f"ari:channel:{SAME_ID}": str(run_id),
        f"ari:channel:{media}": str(run_id),
        f"ari:ext_channel:{media}": "1",
        f"ari:pending_bridge:{media}": json.dumps(
            {"caller_channel_id": SAME_ID, "workflow_run_id": str(run_id)}
        ),
    }
    return run, media


@pytest.mark.asyncio
async def test_a_call_started_by_the_previous_version_goes_on(world):
    run, media = previous_version_call(world, world.a, 7)

    await world.a.send("StasisStart", media)
    assert run.gathered_context["bridge_id"] == "bridge-of-1"
    await world.a.send("StasisEnd", SAME_ID)

    assert world.released == [7]
    assert world.a.hung_up == [media]
    assert f"ari:channel:{SAME_ID}" not in world.redis.store
    assert refusals(world) == []


@pytest.mark.asyncio
async def test_a_call_of_the_previous_version_is_closed_to_another_client(world):
    run, media = previous_version_call(world, world.b, 7)
    before = deepcopy(run), dict(world.redis.store)

    await world.a.send("StasisStart", media)
    await world.a.send("StasisEnd", SAME_ID)
    await world.a.send("ChannelDestroyed", SAME_ID, cause=17, cause_txt="Busy")

    assert (run, world.redis.store) == before
    assert world.released == world.a.bridged == []


@pytest.mark.asyncio
async def test_a_call_of_the_previous_version_is_closed_to_the_client_s_other_pbx(
    world,
):
    run, _ = previous_version_call(world, world.a, 7)
    before = deepcopy(run), dict(world.redis.store)
    other = Pbx(world, 1, 11)

    await other.send("StasisEnd", SAME_ID)

    assert (run, world.redis.store) == before
    assert world.released == []


@pytest.mark.asyncio
async def test_a_media_mark_the_previous_version_took_from_a_pbx_hides_no_call(world):
    world.redis.store[f"ari:ext_channel:{SAME_ID}"] = "1"
    run = await world.b.call_arrives(SAME_ID)
    assert run.gathered_context["bridge_id"] == "bridge-of-2"


@pytest.mark.asyncio
async def test_a_transfer_dialed_by_the_previous_version_still_fails_at_once(world):
    """It kept the destination under the id Asterisk chose."""
    run, _ = previous_version_call(world, world.a, 7)
    await world.a.transfers_call(run, "transfer-a")
    world.redis.store["ari:transfer_channel:1767261600.99"] = "transfer-a"

    await world.a.send("ChannelDestroyed", "1767261600.99", cause=17, cause_txt="Busy")

    failed = (TransferEventType.TRANSFER_FAILED, "1767261600.99")
    assert await outcome(world, "transfer-a") == failed


@pytest.mark.asyncio
async def test_a_previous_transfer_key_of_another_client_hides_no_hangup(world):
    """B's old key has the id of a channel of A: A's hangup is still a hangup."""
    run_b, _ = previous_version_call(world, world.b, 7)
    await world.b.transfers_call(run_b, "transfer-b")
    run_a = await world.a.call_arrives("1767261600.99")
    world.redis.store["ari:transfer_channel:1767261600.99"] = "transfer-b"

    await world.a.send(
        "ChannelDestroyed", "1767261600.99", cause=16, cause_txt="Normal"
    )

    assert await outcome(world, "transfer-b") is None
    assert world.released == [run_a.id]


@pytest.mark.asyncio
async def test_a_call_of_the_previous_manager_can_be_transferred(world):
    """The API is updated before the manager: the old one keeps the channels."""
    run, media = previous_version_call(world, world.a, 7)
    run.gathered_context["bridge_id"] = "bridge-of-1"
    # Another client's call took the key: same channel id, previous manager.
    world.redis.store[f"ari:channel:{SAME_ID}"] = "9"
    destination = await world.a.transfers_call(run, "transfer-a")
    # The keys the previous manager looks up, by the names it knows.
    assert world.redis.store[f"ari:transfer_channel:{destination}"] == "transfer-a"

    transfer, _ = await world.a.strategies_for(run)
    assert await transfer.execute_transfer(world.a.call_context(run)) is True

    assert world.a.swaps == [("bridge-of-1", destination), ("bridge-of-1", media)]
    assert world.redis.store[f"ari:channel:{destination}"] == "7"
