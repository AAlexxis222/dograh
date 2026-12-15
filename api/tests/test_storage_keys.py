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
