"""Ownership checks for storage keys that come from a client or from tenant-editable configuration.

A key like that is checked against the caller's organization before it is stored or fetched.
Pure: imports no storage.
"""

import re

# recordings/{org_id}/{recording_id}/{file}. The file is one segment, so run artifacts
# (recordings/{run_id}/user.wav, recordings/{run_id}/noveum/{kind}/{uuid}.wav) never match.
ORG_RECORDING_KEY = re.compile(r"recordings/(\d+)/([a-zA-Z0-9_-]+)/([^/]+)")


def is_org_recording_key(key: str, organization_id: int | None) -> bool:
    match = ORG_RECORDING_KEY.fullmatch(key)
    return (
        organization_id is not None
        and match is not None
        and int(match.group(1)) == organization_id
    )


def is_under_org_prefix(key: str, prefix: str, organization_id: int | None) -> bool:
    """True when ``key`` is ``{prefix}/{organization_id}/...`` (the trailing slash keeps org 5 out of org 50)."""
    return organization_id is not None and key.startswith(
        f"{prefix}/{organization_id}/"
    )
