import pytest

from api.services.integrations.noveum.collector import build_audio_storage_key
from api.utils.storage_keys import (
    OrgRecordingKey,
    is_org_recording_key,
    is_under_org_prefix,
    parse_org_recording_key,
)


def test_parse_org_recording_key_names_its_segments():
    assert parse_org_recording_key(
        "recordings/42/abc12345/greeting.wav"
    ) == OrgRecordingKey(org_id=42, recording_id="abc12345", filename="greeting.wav")
    assert parse_org_recording_key("recordings/42/user.wav") is None
    assert parse_org_recording_key("campaigns/42/abc12345/a.csv") is None


def test_org_recording_key_accepts_own_org_only():
    key = "recordings/42/abc12345/greeting.wav"
    assert is_org_recording_key(key, 42)
    assert not is_org_recording_key(key, 7)
    assert not is_org_recording_key(key, None)


def test_org_recording_key_rejects_run_artifacts_and_other_shapes():
    assert not is_org_recording_key("recordings/42/user.wav", 42)
    assert not is_org_recording_key("recordings/42/noveum/user/u.wav", 42)
    assert not is_org_recording_key("recordings/42.wav", 42)


def test_under_org_prefix_matches_the_whole_org_segment():
    assert is_under_org_prefix("ambient-noise/5/1/x.wav", "ambient-noise", 5)
    assert not is_under_org_prefix("ambient-noise/50/1/x.wav", "ambient-noise", 5)
    assert not is_under_org_prefix("campaigns/5x/a.csv", "campaigns", 5)
    assert not is_under_org_prefix("campaigns/5/a.csv", "ambient-noise", 5)
    assert not is_under_org_prefix("ambient-noise/5/1/x.wav", "ambient-noise", None)


@pytest.mark.parametrize(
    "key",
    [
        # Uploaded before filenames were sanitised: the name kept its slash.
        "recordings/42/abc12345/intro/greeting.webm",
        # The earlier upload route: recordings/{org}/{workflow_id}/{recording_id}/{file}.
        "recordings/42/123/abc12345/hello.wav",
    ],
    ids=["slash_in_filename", "workflow_id_segment"],
)
def test_legacy_org_recording_keys_are_accepted_for_the_own_org_only(key):
    assert is_org_recording_key(key, 42)
    assert not is_org_recording_key(key, 7)


@pytest.mark.parametrize("kind", ["user", "bot"])
def test_noveum_run_artifacts_match_no_org_even_when_the_org_id_is_the_run_id(kind):
    key = build_audio_storage_key(42, kind, "0b6f4c1e")
    assert parse_org_recording_key(key) is None
    assert not is_org_recording_key(key, 42)
