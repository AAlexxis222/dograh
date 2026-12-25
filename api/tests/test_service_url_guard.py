"""VOZ-N0-41: service URLs honour URL_GUARD_ENFORCE (VOZ-AC-B5-91, VOZ-AC-B0-30)."""

import asyncio
import concurrent.futures
import contextlib
import hashlib
import inspect
import socket
import threading
import time
from secrets import token_hex
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import httpx2
import openai
import pytest
import websockets.asyncio.client
import websockets.asyncio.server
from fastapi import HTTPException
from pipecat.services.azure.realtime.llm import AzureRealtimeLLMService
from pipecat.services.huggingface.llm import HuggingFaceLLMService
from pipecat.utils.run_context import run_id_var

from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.client_urls import DEEPGRAM_NOVA_HOST_REFUSAL
from api.services.configuration.options import DEEPGRAM_BASE_URLS
from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    DeepgramTTSConfiguration,
    ElevenlabsSTTConfiguration,
    ElevenlabsTTSConfiguration,
    OpenAILLMService,
    ServiceProviders,
    SpeachesLLMConfiguration,
    SpeachesSTTConfiguration,
    SpeachesTTSConfiguration,
)
from api.services.gen_ai.embedding.azure_openai_service import (
    AzureOpenAIEmbeddingService,
)
from api.services.gen_ai.embedding.openai_service import OpenAIEmbeddingService
from api.services.pipecat.audio_config import AudioConfig
from api.services.pipecat.openai_llm import DograhOpenAIResponsesLLMService
from api.services.pipecat.pinned_clients import WEBSOCKET_HOST_REFUSAL
from api.services.pipecat.realtime.azure_realtime import DograhAzureRealtimeLLMService
from api.services.pipecat.service_factory import (
    create_llm_service_from_provider,
    create_realtime_llm_service,
    create_stt_service,
    create_tts_service,
)
from api.services.security import egress_clients, egress_guard
from api.services.security.egress_guard import (
    EgressBlocked,
    EgressTarget,
    ServiceHostUnresolved,
    _ResolutionCache,
    build_resolving_service_hosts,
    check_service_url,
    check_tool_url,
)
from api.tests.service_tuning._golden import REALTIME_CASES
from api.tests.test_service_builds_resolve_off_the_loop import FACTORY_CASES

PUBLIC_IP = "93.184.216.34"  # what conftest's public_dns resolves every name to
IMDS = "http://169.254.169.254/latest/meta-data/"
KEY = token_hex(12)  # generated per run
AUDIO = AudioConfig(transport_in_sample_rate=16000, transport_out_sample_rate=16000)

pytestmark = pytest.mark.usefixtures("public_dns")


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/latest/meta-data",
        "http://redis:6379",
        "http://minio:9000/v1",
        "http://postgres:5432",
        "http://10.0.0.10/v1",
        "http://localhost:11434/v1",
    ],
)
def test_factory_refuses_internal_base_url_in_a_cell(enforced, url):
    with pytest.raises(
        HTTPException
    ) as e:  # red today: DID NOT RAISE (oss returns early)
        create_llm_service_from_provider(
            provider=ServiceProviders.OPENAI.value,
            model="gpt-4.1",
            api_key=KEY,
            base_url=url,
        )
    assert e.value.status_code == 400 and "tool_url_blocked" in e.value.detail


def test_validator_refuses_internal_url_in_a_cell(enforced):
    result = UserConfigurationValidator()._validate_service(
        SpeachesLLMConfiguration(), "llm"
    )
    assert (
        len(result) == 1 and "tool_url_blocked" in result[0]["message"]
    )  # red today: result == []


def test_embeddings_refuse_internal_url_in_a_cell(enforced):
    with pytest.raises(
        ValueError, match="tool_url_blocked"
    ):  # red today: DID NOT RAISE
        OpenAIEmbeddingService(
            db_client=SimpleNamespace(), api_key=KEY, base_url="http://10.0.0.10/v1"
        )


def test_azure_embeddings_refuse_internal_endpoint_in_a_cell(enforced):
    with pytest.raises(ValueError, match="tool_url_blocked"):
        AzureOpenAIEmbeddingService(
            db_client=SimpleNamespace(), api_key=KEY, endpoint="http://10.0.0.10"
        )


def test_azure_embeddings_keep_internal_endpoint_with_guard_off_in_oss(monkeypatch):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    AzureOpenAIEmbeddingService(
        db_client=SimpleNamespace(), api_key=KEY, endpoint="http://10.0.0.10"
    )


def test_control_flag_off_oss_keeps_local_urls(
    monkeypatch,
):  # regression (today's OSS behaviour)
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    create_llm_service_from_provider(
        provider=ServiceProviders.OPENAI.value,
        model="gpt-4.1",
        api_key=KEY,
        base_url="http://localhost:11434/v1",
    )


@pytest.mark.parametrize("url", ["wss://el.example.com/x", "ws://el.example.com/x"])
def test_check_service_url_accepts_ws_and_wss(enforced, url):
    target = check_service_url(url, field="base_url")
    assert target == EgressTarget(host="el.example.com", address=PUBLIC_IP)


def test_check_service_url_refuses_other_schemes(enforced):
    with pytest.raises(EgressBlocked) as e:
        check_service_url("ftp://example.com", field="base_url")
    assert e.value.reason == "scheme 'ftp' is not one of http, https, ws, wss"


@pytest.mark.parametrize("url", [None, ""])
def test_check_service_url_refuses_empty(enforced, url):
    with pytest.raises(EgressBlocked) as e:
        check_service_url(url, field="base_url")
    assert e.value.reason == "the URL has no host"


@pytest.mark.parametrize(
    "url, port", [("wss://el.example.com/x", 443), ("ws://el.example.com/x", 80)]
)
def test_check_service_url_default_port_follows_the_scheme(
    enforced, monkeypatch, url, port
):
    seen = []

    def fake_getaddrinfo(host, requested_port, *a, **k):
        seen.append((host, requested_port))
        return [(socket.AF_INET, 1, 6, "", (PUBLIC_IP, requested_port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    check_service_url(url, field="base_url")
    assert seen == [("el.example.com", port)]


def test_check_service_url_guard_off_returns_empty_target(monkeypatch):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    assert (
        check_service_url("http://localhost:11434/v1", field="base_url")
        == EgressTarget()
    )


def test_tool_urls_still_refuse_ws(enforced):
    with pytest.raises(EgressBlocked):
        check_tool_url("wss://example.com")


# --- no DNS lookup on the event loop (live calls share it) ---


def _lookup_threads(monkeypatch) -> list[int]:
    """Record the thread of every DNS lookup; every name resolves to the public address."""
    threads = []

    def fake_getaddrinfo(host, port, *a, **k):
        threads.append(threading.get_ident())
        return [(socket.AF_INET, 1, 6, "", (PUBLIC_IP, port))]

    monkeypatch.setattr("socket.getaddrinfo", fake_getaddrinfo)
    return threads


async def test_validator_resolves_no_service_host_on_the_event_loop(
    enforced, monkeypatch
):
    threads = _lookup_threads(monkeypatch)
    configuration = SimpleNamespace(
        llm=SpeachesLLMConfiguration(base_url="https://llm.example.com/v1"),
        stt=SpeachesSTTConfiguration(base_url="https://stt.example.com/v1"),
        tts=SpeachesTTSConfiguration(base_url="https://tts.example.com/v1"),
        embeddings=None,
        realtime=None,
        is_realtime=False,
        llm_fallback=None,
    )
    await UserConfigurationValidator().validate(configuration)
    assert threads  # the hosts were checked
    # validate() runs every check on a worker thread (review r3, RUL-r3-5): none on the loop
    assert threading.get_ident() not in threads


class _LoopWatch:
    """The longest time, in seconds, the event loop went without running a ticker task of the test."""

    def __init__(self):
        self.longest = 0.0
        self._last = time.monotonic()
        self._ticker = None

    async def _tick(self):
        while True:
            await asyncio.sleep(0.01)
            self._note()

    def _note(self):
        now = time.monotonic()
        self.longest = max(self.longest, now - self._last)
        self._last = now

    async def __aenter__(self):
        self._ticker = asyncio.create_task(self._tick())
        await asyncio.sleep(0.02)
        self.longest, self._last = 0.0, time.monotonic()
        return self

    async def __aexit__(self, *exc):
        self._note()  # a block that ended the body is counted although the ticker did not run after it
        self._ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._ticker


@contextlib.asynccontextmanager
async def _dripping_server(seconds: float, every: float):
    """A local HTTP server that answers every request one byte of a response every ``every`` s for ``seconds``."""
    handlers = set()
    response = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 2\r\n\r\n{}"

    async def handle(reader, writer):
        handlers.add(asyncio.current_task())
        await reader.readuntil(b"\r\n\r\n")
        for byte in response[: int(seconds / every)]:
            if writer.is_closing():
                break
            writer.write(bytes([byte]))
            await asyncio.sleep(every)
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
    finally:
        for handler in handlers:
            handler.cancel()
        server.close()
        server.close_clients()
        await server.wait_closed()


async def test_a_dripping_tenant_server_holds_neither_the_loop_nor_the_save(
    monkeypatch,
):
    # Review r3 (9ec1ad5d6899, 71e822e75122): the key check's timeout bounded each read, not the request, and it
    # ran on the event loop of the async validate(): a server that sends a byte inside every window held the loop.
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    monkeypatch.setattr(
        "api.services.configuration.check_validity._KEY_CHECK_TIMEOUT_SECONDS", 1.0
    )
    async with _dripping_server(seconds=5.0, every=0.3) as base_url:
        configuration = SimpleNamespace(
            llm=OpenAILLMService(api_key=KEY, base_url=base_url),
            stt=None,
            tts=None,
            embeddings=None,
            realtime=None,
            is_realtime=False,
            llm_fallback=None,
        )
        started = time.monotonic()
        async with _LoopWatch() as watch:
            with pytest.raises(ValueError) as e:
                await UserConfigurationValidator().validate(configuration)
        elapsed = time.monotonic() - started
    assert watch.longest < 0.2  # red today: the loop is held while the check reads
    assert elapsed < 2.5  # red without the request deadline: the check reads for 5 s
    (llm,) = [status for status in e.value.args[0] if status["model"] == "llm"]
    assert "did not answer" in llm["message"]


async def test_a_validation_that_outlasts_its_deadline_is_refused(monkeypatch):
    monkeypatch.setattr(
        "api.services.configuration.check_validity._VALIDATION_DEADLINE_SECONDS", 0.2
    )
    gate = threading.Event()
    monkeypatch.setattr(
        UserConfigurationValidator,
        "_validate_configuration",
        lambda self, configuration: gate.wait(5) and [],
    )
    started = time.monotonic()
    try:
        with pytest.raises(ValueError) as e:
            await UserConfigurationValidator().validate(SimpleNamespace())
    finally:
        gate.set()
    assert time.monotonic() - started < 1.5
    ((status,),) = e.value.args
    assert status["model"] == "all" and "did not finish within" in status["message"]


def _default_executor_size(loop) -> int:
    """The worker count of the loop's default executor: the one it has, or the one it builds on first use."""
    executor = getattr(loop, "_default_executor", None)
    if executor is None:
        # The stdlib's default size, as the loop builds it.
        executor = concurrent.futures.ThreadPoolExecutor()
        executor.shutdown()
    return executor._max_workers


async def test_hanging_saves_leave_the_loops_default_executor_free(monkeypatch):
    # Review r4 (1bb881098f42): the checks ran on the loop's default executor, which also serves loop.getaddrinfo
    # (aiohttp and websocket DNS) and every to_thread of the api, so saves that hang on a tenant URL filled it.
    loop = asyncio.get_running_loop()
    gate = threading.Event()
    monkeypatch.setattr(
        UserConfigurationValidator,
        "_validate_configuration",
        lambda self, configuration: gate.wait(10) and [],
    )
    saves = [
        asyncio.create_task(UserConfigurationValidator().validate(SimpleNamespace()))
        for _ in range(_default_executor_size(loop))
    ]
    probes = []
    try:
        await asyncio.sleep(0.1)  # every save has handed its checks over
        probes = [
            asyncio.create_task(asyncio.to_thread(lambda: None)),
            asyncio.create_task(loop.getaddrinfo("127.0.0.1", 80)),
        ]
        done, _ = await asyncio.wait(probes, timeout=2)
        # red today: both wait behind the hanging saves
        assert len(done) == 2, "the loop's default executor is held by the saves"
    finally:
        gate.set()
        await asyncio.gather(*saves, *probes, return_exceptions=True)


async def test_the_checks_log_with_the_request_context(monkeypatch):
    # The log patcher reads pipecat's run id from the context (api/logging_config.py); an executor does not copy
    # the context the way to_thread did.
    seen = []
    monkeypatch.setattr(
        UserConfigurationValidator,
        "_validate_configuration",
        lambda self, configuration: seen.append(run_id_var.get()) or [],
    )
    token = run_id_var.set("run-r4")
    try:
        await UserConfigurationValidator().validate(SimpleNamespace())
    finally:
        run_id_var.reset(token)
    assert seen == ["run-r4"]


async def test_an_async_build_with_a_cold_host_does_not_hold_the_event_loop(
    enforced, monkeypatch
):
    # Review r3 (1cedb2e1c0d4, 4e8385aab6c4, 6a4402c01244): a host that no list of the configuration's URLs names,
    # here the HuggingFace default the factory supplies, met by a service build an async caller runs on the loop.
    from api.services.workflow.qa.llm_config import create_qa_llm_service

    def slow_getaddrinfo(host, port, *a, **k):
        time.sleep(1.0)
        return [(socket.AF_INET, 1, 6, "", (PUBLIC_IP, port))]

    monkeypatch.setattr("socket.getaddrinfo", slow_getaddrinfo)
    qa = SimpleNamespace(
        qa_use_workflow_llm=False,
        qa_provider=ServiceProviders.HUGGINGFACE.value,
        qa_model="meta-llama/Llama-3.1-8B-Instruct",
        qa_api_key=f"hf_{KEY}",
        qa_endpoint=None,
    )
    async with _LoopWatch() as watch:
        try:
            outcome = await create_qa_llm_service(qa, None)
        except HTTPException as e:
            outcome = e
    # red today: the loop waits 1 s for the lookup, then the build is refused
    assert watch.longest < 0.2, f"the event loop was held {watch.longest:.2f} s"
    llm, _ = outcome
    assert isinstance(llm, HuggingFaceLLMService)


async def test_a_factory_default_host_is_resolved_without_holding_the_loop(
    enforced, monkeypatch
):
    # Review r3 (RUL-r3-12 (4)): the HuggingFace default, which no configuration names, behind a lookup of 1 s.
    def slow_getaddrinfo(host, port, *a, **k):
        time.sleep(1.0)
        return [(socket.AF_INET, 1, 6, "", (PUBLIC_IP, port))]

    monkeypatch.setattr("socket.getaddrinfo", slow_getaddrinfo)
    async with _LoopWatch() as watch:
        llm = await build_resolving_service_hosts(
            create_llm_service_from_provider,
            provider=ServiceProviders.HUGGINGFACE.value,
            model="meta-llama/Llama-3.1-8B-Instruct",
            api_key=f"hf_{KEY}",
        )
    assert watch.longest < 0.2, f"the event loop was held {watch.longest:.2f} s"
    assert isinstance(llm, HuggingFaceLLMService)


# --- the validator's key check connects where the guard looked ---


class AsyncWire:
    """Stands in for the network under every async client, of both httpx lines (the openai SDK builds its default
    client on httpx2): records the requests put on the wire and answers each with one fixed response."""

    def __init__(self, status: int, headers: dict[str, str]):
        self.requests = []
        self._status = status
        self._headers = headers

    def patch(self, monkeypatch):
        for line in (httpx, httpx2):

            def handle(request, line=line):
                self.requests.append(request)
                return line.Response(self._status, headers=self._headers)

            mock = line.MockTransport(handle)
            for target in ("AsyncHTTPTransport", "_client.AsyncHTTPTransport"):
                monkeypatch.setattr(
                    f"{line.__name__}.{target}", lambda mock=mock, **kw: mock
                )


def test_validator_key_check_is_pinned_to_the_validated_address(enforced, monkeypatch):
    # The public base_url answers with a redirect to the metadata endpoint.
    wire = AsyncWire(302, {"location": IMDS})
    wire.patch(monkeypatch)
    config = OpenAILLMService(api_key=KEY, base_url="https://llm.example.com/v1")
    result = UserConfigurationValidator()._validate_service(config, "llm")
    # red today: the SDK resolves the name again and follows the 302 to 169.254.169.254
    assert [request.url.host for request in wire.requests] == [PUBLIC_IP]
    assert len(result) == 1  # the unfollowed redirect is an error, not a valid key


@pytest.mark.parametrize("guard", ["enforced", "off"])
def test_validator_key_check_waits_10_s_at_most_and_does_not_retry(
    monkeypatch, request, guard
):
    # Review r2 (71e822e75122): the check runs inside the async validate(), so a tenant URL that never answers
    # held the worker's loop for the SDK's 600 s read timeout, three times.
    if guard == "enforced":
        request.getfixturevalue("enforced")
    else:
        monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
        monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    wire = AsyncWire(500, {})
    wire.patch(monkeypatch)
    config = OpenAILLMService(api_key=KEY, base_url="https://llm.example.com/v1")
    result = UserConfigurationValidator()._validate_service(config, "llm")
    assert len(result) == 1
    (sent,) = wire.requests  # red today: two retries follow the 500
    assert sent.extensions["timeout"]["read"] == 10.0  # red today: 600


def test_the_key_check_closes_its_client(enforced, monkeypatch):
    # Review r4 (95ea1c17c84e): a client left open holds its connection past the check's own event loop.
    AsyncWire(500, {}).patch(monkeypatch)
    clients = []
    build_client = EgressTarget.httpx_client

    def recording_client(self, **kwargs):
        clients.append(build_client(self, **kwargs))
        return clients[-1]

    monkeypatch.setattr(EgressTarget, "httpx_client", recording_client)
    config = OpenAILLMService(api_key=KEY, base_url="https://llm.example.com/v1")
    assert len(UserConfigurationValidator()._validate_service(config, "llm")) == 1
    (client,) = clients
    assert client.is_closed


# --- the resolution cache: answers, never verdicts ---


class _Resolver:
    """A DNS that answers what the test sets, counting lookups; None makes the lookup fail."""

    def __init__(self, monkeypatch, address):
        self.address = address
        self.lookups = 0
        monkeypatch.setattr("socket.getaddrinfo", self)

    def __call__(self, host, port, *a, **k):
        self.lookups += 1
        if self.address is None:
            raise socket.gaierror(socket.EAI_AGAIN, "temporary failure")
        return [(socket.AF_INET, 1, 6, "", (self.address, port))]


class _Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _cache(**settings) -> tuple[_ResolutionCache, _Clock]:
    """A cache of the test's own on a hand-moved clock; ``settings`` override the service check's defaults."""
    clock = _Clock()
    return _ResolutionCache(clock=clock, **settings), clock


def test_a_host_that_turns_internal_is_answered_anew_once_its_entry_expires(
    monkeypatch,
):
    cache, clock = _cache()
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    assert cache.resolve("llm.example.com", 443) == (PUBLIC_IP,)
    dns.address = "10.0.0.10"
    clock.now += 59
    assert cache.resolve("llm.example.com", 443) == (PUBLIC_IP,)  # cached answer
    assert dns.lookups == 1
    clock.now += 2
    # The new answer, not a cached verdict: the check judges it and refuses the internal address.
    assert cache.resolve("llm.example.com", 443) == ("10.0.0.10",)
    assert dns.lookups == 2


def test_a_failed_lookup_is_cached_and_refused_again(enforced, monkeypatch):
    dns = _Resolver(monkeypatch, None)
    for _ in range(2):
        with pytest.raises(EgressBlocked) as e:
            check_service_url("https://llm.example.com/v1", field="base_url")
        # The refusal says a resolver failure may be temporary (review r1, 98e6b3bd0ccb).
        assert e.value.reason == (
            "the host name could not be resolved (DNS failure; retry if the host is correct)"
        )
    assert dns.lookups == 1


def test_the_cache_keeps_at_most_its_bound(monkeypatch):
    cache, _ = _cache(size=2)
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    for host in ("h0.example.com", "h1.example.com", "h2.example.com"):
        cache.resolve(host, 443)
    cache.resolve("h1.example.com", 443)
    cache.resolve("h2.example.com", 443)
    assert dns.lookups == 3  # the two most recent are still held
    cache.resolve("h0.example.com", 443)
    assert dns.lookups == 4  # the least recently used went


# --- the guard judges the exact URL the client uses (review r1 bf601ab39259, aa5d2aac9673; r2 9f7d8d355b63) ---


@pytest.mark.parametrize(
    "config, role",
    [
        # Deepgram's documented regional switch: its client gets https://api.eu.deepgram.com.
        (DeepgramSTTConfiguration(api_key=KEY, base_url="api.eu.deepgram.com"), "stt"),
        # Pipecat's ElevenLabs STT builds wss://{host}/... from the bare host.
        (
            ElevenlabsSTTConfiguration(
                api_key=KEY, base_url="api.eu.residency.elevenlabs.io"
            ),
            "stt",
        ),
        (
            ElevenlabsTTSConfiguration(
                api_key=KEY, voice="v", base_url=" https://api.elevenlabs.io "
            ),
            "tts",
        ),
    ],
)
def test_a_bare_or_padded_value_the_runtime_accepts_is_saved(
    enforced, monkeypatch, config, role
):
    monkeypatch.setattr(
        UserConfigurationValidator, "_check_deepgram_api_key", lambda *a: True
    )
    assert UserConfigurationValidator()._validate_service(config, role) == []


def test_a_bare_elevenlabs_stt_host_builds_in_a_cell(enforced):
    user_config = SimpleNamespace(
        stt=SimpleNamespace(
            provider=ServiceProviders.ELEVENLABS.value,
            api_key=KEY,
            model="scribe_v2_realtime",
            language="en",
            base_url="api.eu.residency.elevenlabs.io",
        )
    )
    with patch(
        "api.services.pipecat.service_factory.ElevenLabsRealtimeSTTService"
    ) as stt_service:
        create_stt_service(user_config, AUDIO)
    assert stt_service.call_args.kwargs["base_url"] == "api.eu.residency.elevenlabs.io"


def test_a_padded_elevenlabs_tts_url_builds_in_a_cell(enforced):
    user_config = SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.ELEVENLABS.value,
            api_key=KEY,
            model="eleven_flash_v2_5",
            voice="test-voice",
            speed=1.0,
            base_url=" https://api.elevenlabs.io ",
        )
    )
    with patch(
        "api.services.pipecat.service_factory.ElevenLabsTTSService"
    ) as tts_service:
        create_tts_service(user_config, AUDIO)
    assert tts_service.call_args.kwargs["url"] == "wss://api.elevenlabs.io"


def test_a_bare_speaches_host_is_refused_at_call_start_too(enforced):
    user_config = SimpleNamespace(
        stt=SpeachesSTTConfiguration(base_url="speaches.example.com/v1")
    )
    with pytest.raises(HTTPException) as e:
        create_stt_service(user_config, AUDIO)
    assert "scheme '' is not one of" in e.value.detail


def test_a_bare_host_is_refused_at_save_when_the_client_takes_it_as_is(enforced):
    # Review r2 (9f7d8d355b63): Speaches hands the raw base_url to its client, which needs a scheme.
    result = UserConfigurationValidator()._validate_service(
        SpeachesSTTConfiguration(base_url="speaches.example.com/v1"), "stt"
    )
    (status,) = result  # red today: saved, and STT fails once the call is answered
    assert "scheme '' is not one of http, https, ws, wss" in status["message"]


@pytest.mark.parametrize("url", ["redis", "10.0.0.10", " localhost:11434 "])
def test_a_bare_internal_host_is_still_refused(enforced, url):
    with pytest.raises(EgressBlocked):
        check_service_url(url, field="base_url")


def test_a_blank_service_url_is_refused(enforced):
    with pytest.raises(EgressBlocked):
        check_service_url("   ", field="base_url")


def test_a_failure_entry_expires_after_5_s_while_a_success_is_still_served(
    monkeypatch,
):
    cache, clock = _cache()
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    cache.resolve("ok.example.com", 443)
    dns.address = None
    assert cache.resolve("flaky.example.com", 443) is None
    clock.now += 4
    # A burst within 5 s does not look up again.
    assert cache.resolve("flaky.example.com", 443) is None
    assert dns.lookups == 2
    dns.address = PUBLIC_IP
    clock.now += 2  # 6 s after the failure: the failure expired, the success did not
    assert cache.resolve("flaky.example.com", 443) == (PUBLIC_IP,)
    assert cache.resolve("ok.example.com", 443) == (PUBLIC_IP,)
    assert dns.lookups == 3  # with failures kept 60 s, the flaky host stays unresolved


# --- a miss on the event loop raises; the wrapper resolves it off the loop (review r3, RUL-r3-10) ---


async def test_an_on_loop_miss_raises_and_looks_nothing_up(monkeypatch):
    cache, _ = _cache()
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    with pytest.raises(ServiceHostUnresolved) as e:
        cache.resolve("cold.example.com", 443)
    assert (e.value.host, e.value.port) == ("cold.example.com", 443)
    assert dns.lookups == 0
    assert not isinstance(e.value, ValueError)  # no caller may read it as a refusal


def test_a_miss_off_the_event_loop_resolves_inline_and_is_stored(monkeypatch):
    cache, _ = _cache()
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    assert cache.resolve("h.example.com", 443) == (PUBLIC_IP,)
    assert cache.resolve("h.example.com", 443) == (PUBLIC_IP,)
    assert dns.lookups == 1


async def test_a_miss_is_resolved_off_the_loop_and_the_build_runs_again(
    enforced, monkeypatch
):
    threads = _lookup_threads(monkeypatch)
    runs = []

    def builder(url, *, field):
        runs.append(url)
        return check_service_url(url, field=field)

    target = await build_resolving_service_hosts(
        builder, "https://svc.example.com/v1", field="base_url"
    )
    assert target == EgressTarget(host="svc.example.com", address=PUBLIC_IP)
    assert len(runs) == 2  # the miss, then the run that reads the cached answer
    assert len(threads) == 1 and threading.get_ident() not in threads


async def test_a_host_that_failed_to_resolve_is_refused_on_the_run_again(
    enforced, monkeypatch
):
    dns = _Resolver(monkeypatch, None)
    with pytest.raises(EgressBlocked, match="could not be resolved"):
        await build_resolving_service_hosts(
            check_service_url, "https://svc.example.com/v1", field="base_url"
        )
    assert dns.lookups == 1  # the failure is read from the cache, not looked up again


async def test_a_build_that_meets_more_hosts_than_the_old_bound_still_builds(
    enforced, monkeypatch
):
    # Review r4 (be16a41f7a63): a fixed number of attempts encoded the largest builder of the factory.
    _lookup_threads(monkeypatch)
    hosts = [f"h{i}.example.com" for i in range(5)]
    runs = []

    def builder():
        runs.append(1)
        return [check_service_url(f"https://{h}/v1", field="base_url") for h in hosts]

    targets = await build_resolving_service_hosts(builder)
    assert [target.host for target in targets] == hosts  # red today: RuntimeError
    assert len(runs) == 6  # one miss per host, then the run that reads them all


async def test_the_wrapper_stops_when_a_host_it_resolved_misses_again(
    enforced, monkeypatch
):
    lookups = []
    # A resolver that never stores: every run misses again.
    monkeypatch.setattr(
        egress_guard._service_resolutions,
        "resolve",
        lambda host, port: lookups.append((host, port)),
    )
    runs = []

    def builder():
        runs.append(1)
        raise ServiceHostUnresolved("svc.example.com", 443)

    with pytest.raises(
        RuntimeError, match="'svc.example.com' port 443 unresolved again"
    ):
        await build_resolving_service_hosts(builder)
    assert len(runs) == 2 and lookups == [("svc.example.com", 443)]


async def test_with_the_guard_off_the_wrapper_builds_once_and_looks_nothing_up(
    monkeypatch,
):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    monkeypatch.setattr("api.utils.url_security.DEPLOYMENT_MODE", "oss")
    dns = _Resolver(monkeypatch, PUBLIC_IP)
    runs = []

    def builder(url, *, field):
        runs.append(url)
        return check_service_url(url, field=field)

    assert (
        await build_resolving_service_hosts(
            builder, "https://svc.example.com/v1", field="base_url"
        )
        == EgressTarget()
    )
    assert len(runs) == 1 and dns.lookups == 0


# --- part B: the OpenAI SDK clients connect to the address the guard checked ---


def _assert_pinned_httpx2(http):
    assert isinstance(http, httpx2.AsyncClient)  # the SDK's own family
    # red today: the SDK's default client
    assert getattr(http._transport, "_address", None) == PUBLIC_IP
    assert http.follow_redirects is False


def test_openai_llm_client_is_pinned_to_the_checked_address(enforced):
    llm = create_llm_service_from_provider(
        provider=ServiceProviders.OPENAI.value,
        model="gpt-4.1",
        api_key=KEY,
        base_url="https://proxy.example.com/v1",
    )
    _assert_pinned_httpx2(llm._client._client)  # AsyncOpenAI -> its http client


async def test_a_timeout_through_the_pinned_client_is_the_sdk_timeout(
    enforced, monkeypatch
):
    # nothing leaves the test, red or green (before the build)
    AsyncWire(200, {}).patch(monkeypatch)
    llm = await build_resolving_service_hosts(
        create_llm_service_from_provider,
        provider=ServiceProviders.OPENAI.value,
        model="gpt-4.1",
        api_key=KEY,
        base_url="https://proxy.example.com/v1",
    )

    async def time_out(transport, request):
        raise httpx2.ReadTimeout("timed out", request=request)

    monkeypatch.setattr(
        egress_clients._PinnedHttpx2Transport, "handle_async_request", time_out
    )
    with pytest.raises(
        openai.APITimeoutError
    ):  # red today: the call never reaches the pinned transport
        await llm._client.with_options(max_retries=0).chat.completions.create(
            model="gpt-4.1", messages=[{"role": "user", "content": "hi"}]
        )


def test_responses_llm_client_is_pinned_to_the_checked_address(enforced):
    llm = create_llm_service_from_provider(
        provider=ServiceProviders.OPENAI.value,
        model="gpt-4.1",
        api_key=KEY,
        base_url="https://proxy.example.com/v1",
        tuning={"llm": {"openai": {"options": {"api": "responses"}}}},
    )
    assert isinstance(llm, DograhOpenAIResponsesLLMService)  # not the chat path
    _assert_pinned_httpx2(llm._client._client)


@pytest.mark.parametrize(
    "endpoint, client_class",
    [
        ("https://x.openai.azure.com/openai/v1", openai.AsyncOpenAI),
        ("https://x.openai.azure.com", openai.AsyncAzureOpenAI),
    ],
    ids=["v1", "classic"],
)
def test_azure_llm_client_is_pinned_on_both_api_surfaces(
    enforced, monkeypatch, endpoint, client_class
):
    def build():
        return create_llm_service_from_provider(
            provider=ServiceProviders.AZURE.value,
            model="gpt-4.1",
            api_key=KEY,
            endpoint=endpoint,
        )._client

    client = build()
    # the same build, not pinned: what copy() must keep
    monkeypatch.delenv("URL_GUARD_ENFORCE")
    unpinned = build()
    assert type(client) is client_class
    assert client.base_url == unpinned.base_url
    _assert_pinned_httpx2(client._client)


@pytest.mark.parametrize(
    "case",
    [
        "llm.openrouter/base_url",
        "llm.speaches",
        "llm.huggingface/default",
        "llm.minimax/default",
        "llm.sarvam/default",
    ],
)
def test_openai_compatible_llm_clients_are_pinned(enforced, case):
    # review r1 27b55615afd2
    build, args, kwargs = FACTORY_CASES[case]
    _assert_pinned_httpx2(build(*args, **kwargs)._client._client)


@pytest.mark.parametrize(
    "role, config",
    [
        (
            "tts",
            SimpleNamespace(
                tts=SimpleNamespace(
                    provider=ServiceProviders.OPENAI.value,
                    api_key=KEY,
                    model="gpt-4o-mini-tts",
                    voice="alloy",
                    speed=1.0,
                    base_url="https://tts.example.com/v1",
                )
            ),
        ),
        (
            "stt",
            SimpleNamespace(
                stt=SimpleNamespace(
                    provider=ServiceProviders.OPENAI.value,
                    api_key=KEY,
                    model="gpt-4o-transcribe",
                    language=None,
                    base_url="https://stt.example.com/v1",
                )
            ),
        ),
        (
            "stt",
            SimpleNamespace(
                stt=SpeachesSTTConfiguration(
                    base_url="https://speaches.example.com/v1", model="whisper-1"
                )
            ),
        ),
        (
            "tts",
            SimpleNamespace(
                tts=SpeachesTTSConfiguration(
                    base_url="https://speaches.example.com/v1",
                    model="kokoro",
                    voice="fettah",
                )
            ),
        ),
    ],
    ids=["openai-tts", "openai-stt", "speaches-stt", "speaches-tts"],
)
def test_openai_tts_and_stt_clients_are_pinned(enforced, role, config):
    create = create_tts_service if role == "tts" else create_stt_service
    service = create(config, AUDIO)
    _assert_pinned_httpx2(service._client._client)


@pytest.mark.parametrize(
    "build",
    [
        lambda: OpenAIEmbeddingService(
            db_client=SimpleNamespace(),
            api_key=KEY,
            base_url="https://emb.example.com/v1",
        ),
        lambda: AzureOpenAIEmbeddingService(
            db_client=SimpleNamespace(),
            api_key=KEY,
            endpoint="https://x.openai.azure.com",
        ),
    ],
    ids=["openai", "azure"],
)
def test_embedding_clients_are_pinned(enforced, build):
    _assert_pinned_httpx2(build().client._client)


def test_dograh_embeddings_are_not_pinned(enforced, monkeypatch):
    # The MPS URL is the operator's: no check, so no address to pin to.
    def never_checked(*args, **kwargs):
        raise AssertionError("the operator's MPS URL is not a tenant URL")

    monkeypatch.setattr(
        "api.services.gen_ai.embedding.openai_service.check_service_url",
        never_checked,
    )
    from api.services.gen_ai.embedding.dograh_service import DograhEmbeddingService

    service = DograhEmbeddingService(db_client=SimpleNamespace(), api_key=KEY)
    assert getattr(service.client._client._transport, "_address", None) is None


def test_pinned_transport_keeps_the_connection_limits(enforced, monkeypatch):
    from pipecat.services.openai import base_llm
    from pipecat.services.openai.llm import OpenAILLMService as PipecatOpenAILLMService

    from api.services.pipecat.pinned_clients import _PINNED_OPENAI_SDK_LIMITS

    # The limits pipecat gives its unpinned OpenAI client, read where it builds them.
    pipecat_limits = []
    real_limits = base_llm.connection_limits

    def recording_limits(**kwargs):
        pipecat_limits.append(kwargs)
        return real_limits(**kwargs)

    monkeypatch.setattr(base_llm, "connection_limits", recording_limits)
    PipecatOpenAILLMService(api_key=KEY)
    assert pipecat_limits == [
        {
            "max_keepalive_connections": _PINNED_OPENAI_SDK_LIMITS.max_keepalive_connections,
            "max_connections": _PINNED_OPENAI_SDK_LIMITS.max_connections,
            "keepalive_expiry": _PINNED_OPENAI_SDK_LIMITS.keepalive_expiry,
        }
    ], (
        "pipecat changed its OpenAI client limits: update _PINNED_OPENAI_SDK_LIMITS in pinned_clients.py"
    )

    built = []
    real_transport = httpx2.AsyncHTTPTransport

    def recording_transport(**kwargs):
        built.append(kwargs)
        return real_transport(**kwargs)

    monkeypatch.setattr(httpx2, "AsyncHTTPTransport", recording_transport)
    create_llm_service_from_provider(
        provider=ServiceProviders.OPENAI.value,
        model="gpt-4.1",
        api_key=KEY,
        base_url="https://proxy.example.com/v1",
    )
    # red today: the pinned transport of the SDK's client does not exist, so none is
    # built with these limits
    assert [
        kwargs for kwargs in built if kwargs.get("limits") is _PINNED_OPENAI_SDK_LIMITS
    ] == [{"trust_env": False, "limits": _PINNED_OPENAI_SDK_LIMITS}]


# --- part B: the websocket services, Flux and Azure realtime connect to the address
# the guard checked ---


def _elevenlabs_tts_config(base_url="https://el.example.com"):
    return SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.ELEVENLABS.value,
            api_key=KEY,
            model="eleven_flash_v2_5",
            voice="voice-id",
            speed=1.0,
            base_url=base_url,
        )
    )


async def test_websocket_service_connects_to_the_checked_address(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    # On the loop a cold host raises ServiceHostUnresolved: build the way the async
    # callers do.
    tts = await build_resolving_service_hosts(
        create_tts_service, _elevenlabs_tts_config(), AUDIO
    )
    await tts._websocket_connect(
        "wss://el.example.com/v1/text-to-speech/x/stream-input"
    )
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP  # red today: no host kwarg
    assert connect.call_args.kwargs.get("proxy", "unset") is None


@pytest.mark.parametrize(
    "case, uri",
    [
        ("stt.deepgram/flux-ctor-url", "wss://flux.example.com/v2/listen"),
        ("tts.deepgram/base_url", "wss://api.eu.deepgram.com/v1/speak"),
        ("tts.deepgram/flux", "wss://api.eu.deepgram.com/v2/speak"),
        ("stt.elevenlabs", "wss://api.elevenlabs.io/v1/speech-to-text/realtime"),
        ("stt.openai/realtime", "wss://stt.example.com/v1/realtime"),
    ],
)
async def test_websocket_services_connect_to_the_checked_address(
    enforced, monkeypatch, case, uri
):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    build, args, kwargs = FACTORY_CASES[case]
    service = await build_resolving_service_hosts(build, *args, **kwargs)
    # OpenAI realtime STT hands the URI over as a keyword (openai/stt.py:566-567).
    await service._websocket_connect(uri=uri)
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP  # red today: no host kwarg
    assert connect.call_args.kwargs.get("proxy", "unset") is None
    assert connect.call_args.args == (uri,)


async def test_murf_opens_its_socket_on_the_checked_address(enforced, monkeypatch):
    # Driven through Murf's own connect: the pin only reaches a socket opened by the
    # inherited connector.
    connect = AsyncMock(return_value=MagicMock(send=AsyncMock()))
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    build, args, kwargs = FACTORY_CASES["tts.murf/default"]
    murf = await build_resolving_service_hosts(build, *args, **kwargs)
    await murf._connect_websocket()
    (uri,) = connect.call_args.args
    assert uri.startswith("wss://global.api.murf.ai/v1/speech/stream-input?")
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP
    assert connect.call_args.kwargs.get("proxy", "unset") is None


async def test_pinned_websocket_refuses_another_host(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    tts = await build_resolving_service_hosts(
        create_tts_service, _elevenlabs_tts_config(), AUDIO
    )
    with pytest.raises(egress_guard.ToolUrlBlocked) as e:
        await tts._websocket_connect("wss://other.example.com/x")
    assert e.value.reason == WEBSOCKET_HOST_REFUSAL
    assert e.value.where == "url host 'other.example.com'"
    assert connect.await_count == 0


async def test_a_pinned_websocket_opens_on_a_checked_host_that_ends_in_a_dot(
    enforced, monkeypatch
):
    # review r1 1e13ab42f70f: the guard accepts the dotted host, so its socket opens
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    tts = await build_resolving_service_hosts(
        create_tts_service, _elevenlabs_tts_config("https://el.example.com."), AUDIO
    )
    # red before the fix: ToolUrlBlocked
    await tts._websocket_connect(
        "wss://el.example.com./v1/text-to-speech/x/stream-input"
    )
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP


async def test_azure_realtime_connects_to_the_checked_address(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr(
        "pipecat.services.openai.realtime.llm.websocket_connect", connect
    )
    service = await build_resolving_service_hosts(
        create_realtime_llm_service, REALTIME_CASES["realtime.azure_realtime"], AUDIO
    )
    service.create_task = MagicMock(side_effect=lambda coroutine: coroutine.close())
    await service._connect()
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP  # red today: no host kwarg
    assert connect.call_args.kwargs.get("proxy", "unset") is None


# review r1 c6607b56b01c: the rest of the pinned copy of pipecat's connect body


async def _pinned_azure_realtime(monkeypatch, connect):
    monkeypatch.setattr(
        "pipecat.services.openai.realtime.llm.websocket_connect", connect
    )
    return await build_resolving_service_hosts(
        create_realtime_llm_service, REALTIME_CASES["realtime.azure_realtime"], AUDIO
    )


async def test_the_pinned_azure_connect_starts_the_receive_task(enforced, monkeypatch):
    service = await _pinned_azure_realtime(monkeypatch, AsyncMock())
    receiving = object()
    service._receive_task_handler = MagicMock(return_value=receiving)
    service.create_task = MagicMock()
    await service._connect()
    service.create_task.assert_called_once_with(receiving)
    assert service._receive_task is service.create_task.return_value


@pytest.mark.parametrize(
    "token, headers",
    [(None, {"api-key": "test-key"}), ("tok", {"Authorization": "Bearer tok"})],
    ids=["api-key", "token-provider"],
)
async def test_the_pinned_azure_connect_authenticates_as_pipecat_does(
    enforced, monkeypatch, token, headers
):
    connect = AsyncMock()
    service = await _pinned_azure_realtime(monkeypatch, connect)
    service._token_provider = AsyncMock(return_value=token) if token else None
    service.create_task = MagicMock(side_effect=lambda coroutine: coroutine.close())
    await service._connect()
    assert connect.call_args.kwargs["additional_headers"] == headers


async def test_a_failed_pinned_azure_connect_is_reported_and_leaves_no_socket(
    enforced, monkeypatch
):
    refused = OSError("connection refused")
    service = await _pinned_azure_realtime(monkeypatch, AsyncMock(side_effect=refused))
    service.push_error = AsyncMock()
    await service._connect()
    service.push_error.assert_awaited_once_with(
        error_msg=f"Error connecting: {refused}", exception=refused
    )
    assert service._websocket is None


async def test_the_azure_socket_opens_on_the_checked_address_with_the_endpoints_tls_name(
    enforced, monkeypatch
):
    # The real websockets connect, stopped at the event loop's socket call.
    opened = []

    async def create_connection(factory, host=None, port=None, **kwargs):
        opened.append((host, port, kwargs.get("server_hostname")))
        assert kwargs["ssl"]
        raise OSError("stopped before the network")

    service = await build_resolving_service_hosts(
        create_realtime_llm_service, REALTIME_CASES["realtime.azure_realtime"], AUDIO
    )
    service.push_error = AsyncMock()
    monkeypatch.setattr(
        asyncio.get_running_loop(), "create_connection", create_connection
    )
    await service._connect()
    assert opened == [(PUBLIC_IP, 443, "x.openai.azure.com")]


async def test_a_second_dns_answer_cannot_move_the_pinned_azure_socket(monkeypatch):
    # A real handshake: the local server is the checked address, and DNS now answers another one.
    seen, lookups = [], []

    def record(connection, request):
        seen.append((request.headers["Host"], request.path, request.headers["api-key"]))

    def rebound_getaddrinfo(host, port, *a, **k):
        lookups.append(host)
        return [(socket.AF_INET, 1, 6, "", ("127.0.0.2", port))]

    async with websockets.asyncio.server.serve(
        lambda ws: ws.wait_closed(), "127.0.0.1", 0, process_request=record
    ) as server:
        port = server.sockets[0].getsockname()[1]
        service = DograhAzureRealtimeLLMService(
            api_key=KEY,
            base_url=f"ws://azure.example.com:{port}/openai/v1/realtime?model=m",
        ).pinned_to(EgressTarget("azure.example.com", "127.0.0.1"))
        service.create_task = MagicMock(side_effect=lambda coroutine: coroutine.close())
        service.push_error = AsyncMock()
        monkeypatch.setattr("socket.getaddrinfo", rebound_getaddrinfo)
        await service._connect()
        if service._websocket:
            await service._websocket.close()
    assert lookups == []  # the hostname is not resolved again
    service.push_error.assert_not_awaited()
    assert seen == [(f"azure.example.com:{port}", "/openai/v1/realtime?model=m", KEY)]


# sha256 of the _connect that pipecat's AzureRealtimeLLMService runs at the pinned pipecat (since 1.16 the one
# it inherits from OpenAIRealtimeLLMService): _CheckedAddressAzureRealtimeLLMService._connect copies that body.
_PIPECAT_AZURE_CONNECT_SHA256 = (
    "f633d18e988462f9a6d6137dfb0f2a8c9d5ebe4fe6ba2141918b38600216f09e"
)


def test_the_pinned_azure_connect_copies_the_current_pipecat_body():
    source = inspect.getsource(AzureRealtimeLLMService._connect)
    digest = hashlib.sha256(source.encode()).hexdigest()
    assert digest == _PIPECAT_AZURE_CONNECT_SHA256, (
        "pipecat's AzureRealtimeLLMService._connect changed: re-sync the pinned copy in "
        "api/services/pipecat/realtime/azure_realtime.py, then update _PIPECAT_AZURE_CONNECT_SHA256"
    )


def _flux_service(*, with_ctor_url: bool):
    build, args, kwargs = FACTORY_CASES["stt.deepgram/flux-ctor-url"]
    if not with_ctor_url:
        # The case's base_url is the tuned URL's host (a ctor.url on another host is refused), so the
        # untuned Flux is built on the regional endpoint.
        build, args, kwargs = _case_with_base_url(
            "stt.deepgram/flux-ctor-url", "https://api.eu.deepgram.com"
        )
        kwargs = {**kwargs, "tuning": None}
    return build_resolving_service_hosts(build, *args, **kwargs)


async def test_flux_is_pinned_to_the_tuned_ctor_url(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    flux = await _flux_service(with_ctor_url=True)
    await flux._websocket_connect("wss://flux.example.com/v2/listen")
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP  # red today: no host kwarg
    # A host other than the tuned URL's is refused. The pin compares hosts only, and a ctor.url on another host
    # than base_url is refused at build, so the case's base_url shares this host: this test cannot tell a pin on
    # ctor.url from one on base_url. The untuned test below pins base_url on a different host.
    with pytest.raises(egress_guard.ToolUrlBlocked):
        await flux._websocket_connect("wss://api.eu.deepgram.com/v2/listen")


async def test_flux_is_pinned_to_the_base_url_without_ctor_url(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    flux = await _flux_service(with_ctor_url=False)
    await flux._websocket_connect("wss://api.eu.deepgram.com/v2/listen")
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP  # red today: no host kwarg
    with pytest.raises(egress_guard.ToolUrlBlocked):
        await flux._websocket_connect("wss://flux.example.com/v2/listen")


def test_websockets_connect_takes_a_proxy_argument():
    # pin_websocket passes proxy=None so an environment proxy cannot take the forced
    # host
    assert "proxy" in inspect.signature(websockets.asyncio.client.connect).parameters


async def _assert_session_pinned(session, host):
    """The resolver of a pinned aiohttp session answers the checked address for the host
    and nothing else."""
    try:
        resolver = session.connector._resolver
        assert [r["host"] for r in await resolver.resolve(host, 443)] == [PUBLIC_IP]
        with pytest.raises(OSError):
            await resolver.resolve("other.example.com", 443)
        assert session._middlewares == (egress_clients._refuse_redirects,)
        with pytest.raises(aiohttp.ClientResponseError) as e:
            await egress_clients._refuse_redirects(
                MagicMock(), AsyncMock(return_value=MagicMock(status=302))
            )
        assert (
            e.value.message
            == "redirect refused: pinned connections never follow redirects"
        )
    finally:
        await session.close()


_MINIMAX_SOCKET = "wss://api.minimax.io/ws/v1/t2a_v2_bidi"


async def test_minimax_tts_session_is_pinned(enforced, monkeypatch):
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    build, args, kwargs = FACTORY_CASES["tts.minimax/default"]
    service = await build_resolving_service_hosts(build, *args, **kwargs)
    await service._websocket_connect(_MINIMAX_SOCKET)
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP
    assert connect.call_args.kwargs.get("proxy", "unset") is None
    with pytest.raises(egress_guard.ToolUrlBlocked):
        await service._websocket_connect("wss://other.example.com/x")
    assert connect.await_count == 1


async def test_minimax_tts_session_is_todays_plain_session_with_the_guard_off(
    monkeypatch,
):
    monkeypatch.delenv("URL_GUARD_ENFORCE", raising=False)
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    build, args, kwargs = FACTORY_CASES["tts.minimax/default"]
    service = build(*args, **kwargs)
    await service._websocket_connect(_MINIMAX_SOCKET)
    # no forced host or proxy: nothing changes with the guard off
    assert not {"host", "proxy"} & connect.call_args.kwargs.keys()


async def test_huggingface_stt_session_is_pinned(enforced):
    build, args, kwargs = FACTORY_CASES["stt.huggingface/default"]
    service = await build_resolving_service_hosts(build, *args, **kwargs)
    assert service._session_owner  # _close_session closes the pinned session
    await _assert_session_pinned(service._session, "router.huggingface.co")


def _case_with_base_url(case, base_url):
    """A FACTORY_CASES build whose service config has another base_url."""
    build, (config, audio), kwargs = FACTORY_CASES[case]
    ((role, service),) = vars(config).items()
    config = SimpleNamespace(
        **{role: SimpleNamespace(**{**vars(service), "base_url": base_url})}
    )
    return build, (config, audio), kwargs


# aiohttp keeps one trailing dot of the URL host when it asks the resolver
# (connector.py), so a pinned session must resolve the dotted host the guard accepted.


async def test_huggingface_stt_session_resolves_a_checked_host_that_ends_in_a_dot(
    enforced,
):
    # review r1 5841835c20bc
    build, args, kwargs = _case_with_base_url(
        "stt.huggingface/default", "https://router.huggingface.co./hf-inference"
    )
    service = await build_resolving_service_hosts(build, *args, **kwargs)
    # red before the fix: OSError from the resolver
    await _assert_session_pinned(service._session, "router.huggingface.co.")


async def test_minimax_tts_session_resolves_a_checked_host_that_ends_in_a_dot(
    enforced, monkeypatch
):
    # review r1 f6c5369effc4
    connect = AsyncMock()
    monkeypatch.setattr("pipecat.services.websocket_service.websocket_connect", connect)
    build, args, kwargs = _case_with_base_url(
        "tts.minimax/default", "https://api.minimax.io./v1"
    )
    service = await build_resolving_service_hosts(build, *args, **kwargs)
    await service._websocket_connect("wss://api.minimax.io./ws/v1/t2a_v2_bidi")
    assert connect.call_args.kwargs.get("host") == PUBLIC_IP


@pytest.mark.parametrize(
    "base_url",
    [
        "https://dg-proxy.example.com",
        "http://api.deepgram.com",
        "https://api.deepgram.com:8443",
    ],
)
def test_deepgram_nova_in_a_cell_refuses_a_non_deepgram_host(enforced, base_url):
    config = SimpleNamespace(
        stt=DeepgramSTTConfiguration(api_key=KEY, base_url=base_url)
    )
    with pytest.raises(HTTPException) as e:
        create_stt_service(config, AUDIO)
    assert e.value.status_code == 400
    assert DEEPGRAM_NOVA_HOST_REFUSAL in e.value.detail


@pytest.mark.parametrize(
    "base_url",
    [
        *DEEPGRAM_BASE_URLS,
        *(url.removeprefix("https://") for url in DEEPGRAM_BASE_URLS),
    ],
)
async def test_deepgram_nova_in_a_cell_accepts_the_deepgram_hosts(enforced, base_url):
    config = SimpleNamespace(
        stt=DeepgramSTTConfiguration(api_key=KEY, base_url=base_url)
    )
    service = await build_resolving_service_hosts(create_stt_service, config, AUDIO)
    assert service is not None


def test_validator_refuses_a_non_deepgram_host_for_nova_in_a_cell(enforced):
    statuses = UserConfigurationValidator()._validate_service(
        DeepgramSTTConfiguration(
            api_key=KEY, base_url="https://dg-proxy.example.com"
        ),
        "stt",
    )
    assert len(statuses) == 1
    assert "code=tool_url_blocked" in statuses[0]["message"]
    assert DEEPGRAM_NOVA_HOST_REFUSAL in statuses[0]["message"]


@pytest.mark.parametrize(
    "config, role",
    [
        (
            DeepgramSTTConfiguration(
                api_key=KEY,
                model="flux-general-en",
                language="en",
                base_url="https://dg-proxy.example.com",
            ),
            "stt",
        ),
        (
            DeepgramTTSConfiguration(
                api_key=KEY, base_url="https://dg-proxy.example.com"
            ),
            "tts",
        ),
    ],
    ids=["flux-stt", "tts"],
)
def test_validator_accepts_a_non_deepgram_host_for_flux_and_tts_in_a_cell(
    enforced, monkeypatch, config, role
):
    # review r1 ce0ec9ab0827: these clients are pinned, so the Nova host rule does not apply
    monkeypatch.setattr(
        UserConfigurationValidator, "_check_deepgram_api_key", lambda *a: True
    )
    assert UserConfigurationValidator()._validate_service(config, role) == []
