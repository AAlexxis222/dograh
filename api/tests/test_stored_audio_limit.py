"""A stored audio file above its upload limit is never decoded: ffmpeg's output is held whole in memory by the
process that serves the call, and files stored before uploads were size-limited can be any size."""

import os
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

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
