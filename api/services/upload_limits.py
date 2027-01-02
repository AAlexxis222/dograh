"""Size limits of the direct browser-to-storage uploads, and the lifetime of their signed forms.

Request validation, form signing and the readers of stored files take the limits from here."""

from dataclasses import dataclass


@dataclass(frozen=True)
class UploadLimits:
    max_bytes: int
    expires_in: int = 1800


DOCUMENT = UploadLimits(5 * 1024 * 1024)
RECORDING = UploadLimits(5 * 1024 * 1024)
CAMPAIGN_CSV = UploadLimits(10 * 1024 * 1024, expires_in=900)
AMBIENT_NOISE = UploadLimits(10 * 1024 * 1024)

# A small compressed file can hold hours of audio, and playback keeps the decoded audio in memory.
MAX_AUDIO_SECONDS = 15 * 60
