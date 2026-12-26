"""VOZ-SYNC-15: what the factory's voice branches guarantee whatever class they build."""

import ast
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from loguru import logger
from websockets.protocol import State

from api.services.configuration.registry import (
    DeepgramSTTConfiguration,
    DeepgramTTSConfiguration,
    MurfTTSConfiguration,
)
from api.services.pipecat import service_factory
from api.services.pipecat.service_factory import create_stt_service, create_tts_service
from api.services.pipecat.service_tuning_specs import SPECS
from api.tests.service_tuning._transport import audio_config, user_config_tts


def _build_stt(**fields):
    config = DeepgramSTTConfiguration(api_key="test-key", **fields)
    create_stt_service(SimpleNamespace(stt=config), audio_config())


def _build_tts(**fields):
    config = DeepgramTTSConfiguration(api_key="test-key", **fields)
    create_tts_service(SimpleNamespace(tts=config), audio_config())


# One case per Deepgram service class the factory builds.
DEEPGRAM_BRANCHES = {
    "DeepgramSTTService": lambda: _build_stt(),
    "DeepgramFluxSTTService": lambda: _build_stt(model="flux-general-en"),
    "DeepgramTTSService": lambda: _build_tts(),
    "DeepgramFluxTTSService": lambda: _build_tts(voice="flux-alexis-en"),
}


def test_every_deepgram_service_the_factory_builds_has_a_case():
    tree = ast.parse(Path(service_factory.__file__).read_text(encoding="utf-8"))
    built = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and re.fullmatch(r"Deepgram\w*Service", node.func.id)
    }
    assert built == set(DEEPGRAM_BRANCHES)


@pytest.mark.parametrize("service", DEEPGRAM_BRANCHES)
def test_every_deepgram_service_opts_out_of_model_improvement(service):
    with patch(f"api.services.pipecat.service_factory.{service}") as mock:
        DEEPGRAM_BRANCHES[service]()
    mock.assert_called_once()
    assert mock.call_args.kwargs["mip_opt_out"] is True


def test_a_dialogue_model_drops_and_names_what_it_does_not_take():
    tuning = {
        "tts": {
            "_all": {"ctor": {"silence_time_s": 0.4}},
            "elevenlabs": {
                "ctor": {
                    "auto_mode": True,
                    "enable_ssml_parsing": True,
                    "reconnect_on_error": True,
                },
                "settings": {
                    "speed": 1.1,
                    "similarity_boost": 0.5,
                    "style": 0.3,
                    "use_speaker_boost": True,
                    "stability": 0.4,
                },
            },
        }
    }
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        with patch(
            "api.services.pipecat.service_factory.ElevenLabsDialogueTTSService"
        ) as dialogue:
            create_tts_service(
                user_config_tts(
                    "elevenlabs",
                    model="eleven_v3",
                    base_url="https://api.elevenlabs.io",
                ),
                audio_config(),
                tuning=tuning,
            )
    finally:
        logger.remove(sink)

    kwargs = dialogue.call_args.kwargs
    assert not {"auto_mode", "enable_ssml_parsing"} & kwargs.keys()
    assert kwargs["reconnect_on_error"] is True
    assert kwargs["silence_time_s"] == 0.4
    assert kwargs["settings"].stability == 0.4
    assert kwargs["settings"].extra == {}
    dropped = {
        match[1]
        for line in warnings
        if (match := re.match(r"service_tuning: tts\.elevenlabs\.(\S+) dropped", line))
    }
    assert dropped == {
        "ctor.auto_mode",
        "ctor.enable_ssml_parsing",
        "settings.speed",
        "settings.similarity_boost",
        "settings.style",
        "settings.use_speaker_boost",
    }


def test_every_tuned_elevenlabs_ctor_argument_reaches_the_service():
    ctor = {"auto_mode": True, "enable_ssml_parsing": True, "reconnect_on_error": True}
    assert set(ctor) == SPECS[("tts", "elevenlabs")].ctor_allowed
    config = user_config_tts(
        "elevenlabs",
        model="eleven_flash_v2_5",
        speed=1.0,
        base_url="https://api.elevenlabs.io",
    )
    with patch("api.services.pipecat.service_factory.ElevenLabsTTSService") as tts:
        create_tts_service(
            config,
            audio_config(),
            tuning={"tts": {"elevenlabs": {"ctor": ctor}}},
        )
        create_tts_service(config, audio_config())

    tuned, untuned = (call.kwargs for call in tts.call_args_list)
    assert ctor.items() <= tuned.items()
    # Untuned, pipecat decides the first two; the factory keeps reconnects off.
    assert ctor.keys() & untuned.keys() == {"reconnect_on_error"}
    assert untuned["reconnect_on_error"] is False


def test_a_deepgram_flux_voice_drops_and_names_its_tuning():
    tuning = {
        "tts": {
            "_all": {"ctor": {"silence_time_s": 0.4}},
            "deepgram": {"settings": {"speed": 1.2}, "ctor": {"some_knob": 1}},
        }
    }
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING", format="{message}")
    try:
        with patch(
            "api.services.pipecat.service_factory.DeepgramFluxTTSService"
        ) as flux:
            create_tts_service(
                user_config_tts("deepgram", model="flux", voice="flux-alexis-en"),
                audio_config(),
                tuning=tuning,
            )
    finally:
        logger.remove(sink)

    kwargs = flux.call_args.kwargs
    assert kwargs["settings"].speed == 1.0
    assert "some_knob" not in kwargs
    assert kwargs["silence_time_s"] == 0.4
    dropped = {
        match[1]
        for line in warnings
        if (match := re.match(r"service_tuning: tts\.deepgram\.(\S+) dropped", line))
    }
    # ``tts._all`` does apply, so it is not named.
    assert dropped == {"settings.speed", "ctor.some_knob"}


async def test_building_and_speaking_with_murf_logs_no_text():
    said = "my name is Ana Pruebas and my card ends in 4111"
    socket = SimpleNamespace(state=State.OPEN, send=AsyncMock())
    lines: list[str] = []
    sink = logger.add(lines.append, level="TRACE", format="{message}")
    try:
        murf = create_tts_service(
            SimpleNamespace(tts=MurfTTSConfiguration(api_key="test-key")),
            audio_config(),
        )
        murf._websocket = socket
        frames = [frame async for frame in murf.run_tts(said, "ctx-1")]
    finally:
        logger.remove(sink)

    assert frames == []
    assert said in socket.send.await_args.args[0]  # the text did go to Murf
    assert any(f"{len(said)} characters" in line for line in lines)
    assert not [line for line in lines if said in line]
