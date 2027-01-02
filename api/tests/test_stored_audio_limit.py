"""A stored audio file above its upload limit is never decoded: ffmpeg's output is held whole in memory by the
process that serves the call, and files stored before uploads were size-limited can be any size."""

import io
import os
import secrets
import shutil
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, UploadFile

from api.routes import workflow_recording
from api.services.pipecat import audio_file_cache, recording_audio_cache

MIB = 1024 * 1024


class _StoredFile:
    """A storage object of ``size`` bytes (sparse); remembers where it was downloaded."""

    def __init__(self, size: int):
        self.size = size
        self.local_path = None

    async def adownload_file(self, source_path: str, local_path: str) -> bool:
        self.local_path = local_path
        os.truncate(local_path, self.size)
        return True


async def _play_ambient_noise(monkeypatch, stored, convert):
    monkeypatch.setattr(
        "api.services.storage.get_storage_for_backend", lambda backend: stored
    )
    monkeypatch.setattr(audio_file_cache, "convert_audio_file", convert)
    return await audio_file_cache.get_cached_ambient_noise_path(
        "ambient-noise/7/4/noise.wav", "minio", 16000
    )


async def _play_recording(monkeypatch, stored, convert):
    monkeypatch.setattr(recording_audio_cache, "convert_audio_file", convert)
    object_name = f"recordings/7/clip1/{secrets.token_hex(4)}.wav"
    recording = SimpleNamespace(
        id=1,
        recording_id="clip1",
        organization_id=7,
        storage_key=object_name,
        storage_backend="minio",
    )
    return await recording_audio_cache._download_and_convert(
        recording, 16000, lambda backend: stored
    )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
@pytest.mark.parametrize("output_format", ["pcm", "wav"])
@pytest.mark.parametrize("seconds,kept", [(2, True), (3, False), (60, False)])
async def test_audio_longer_than_the_limit_is_not_kept(
    monkeypatch, tmp_path, output_format, seconds, kept
):
    monkeypatch.setattr(audio_file_cache, "MAX_AUDIO_SECONDS", 2)
    source = tmp_path / "silence.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 44100, 0, "NONE", ""))
        audio.writeframes(bytes(2 * 44100 * seconds))

    converted = await audio_file_cache.convert_audio_file(
        str(source), 16000, output_format
    )

    assert (converted is not None) == kept


@pytest.mark.parametrize("extra", [0, 1], ids=["at-limit", "above-limit"])
async def test_transcription_refuses_a_file_above_the_recording_limit(
    monkeypatch, extra
):
    transcribe = AsyncMock(return_value={"transcript": "hola"})
    monkeypatch.setattr(
        workflow_recording.mps_service_key_client, "transcribe_audio", transcribe
    )
    upload = UploadFile(io.BytesIO(bytes(5 * MIB + extra)), filename="clip.wav")
    user = SimpleNamespace(selected_organization_id=7, provider_id="someone")

    if extra:
        with pytest.raises(HTTPException) as refused:
            await workflow_recording.transcribe_audio(upload, "es", user)
        assert refused.value.status_code == 413
    else:
        await workflow_recording.transcribe_audio(upload, "es", user)

    assert transcribe.await_count == 1 - extra


@pytest.mark.parametrize("extra", [0, 1], ids=["at-limit", "above-limit"])
@pytest.mark.parametrize(
    "play,limit",
    [(_play_ambient_noise, 10 * MIB), (_play_recording, 5 * MIB)],
    ids=["ambient_noise", "recording"],
)
async def test_a_stored_file_above_the_limit_is_never_decoded(
    monkeypatch, tmp_path, play, limit, extra
):
    for module in (audio_file_cache, recording_audio_cache):
        monkeypatch.setattr(module, "CACHE_DIR", str(tmp_path))
    stored = _StoredFile(limit + extra)
    convert = AsyncMock(return_value=b"RIFF")

    played = await play(monkeypatch, stored, convert)

    assert convert.await_count == 1 - extra
    assert (played is None) == bool(extra)
    assert not os.path.exists(stored.local_path)
