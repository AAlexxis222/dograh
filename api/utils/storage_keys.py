"""Ownership checks for storage keys that come from a client or from tenant-editable configuration.

A key like that is checked against the caller's organization before it is stored or fetched.
Pure: imports no storage.
"""

import re
from typing import NamedTuple

# recordings/{org_id}/{recording_id}/{file}. The file may span segments, as in rows
# written before uploads were sanitised and in the older
# recordings/{org_id}/{workflow_id}/{recording_id}/{file} form (there the first id
# segment is the workflow id). Run artifacts never match: recordings/{run_id}/user.wav
# has no file segment, and the Noveum family recordings/{run_id}/noveum/... is
# excluded by name.
_ORG_RECORDING_KEY = re.compile(
    r"recordings/(?P<org_id>\d+)/(?!noveum/)(?P<recording_id>[a-zA-Z0-9_-]+)"
    r"/(?P<filename>.+)"
)


class OrgRecordingKey(NamedTuple):
    org_id: int
    recording_id: str
    filename: str


def parse_org_recording_key(key: str) -> OrgRecordingKey | None:
    """The segments of an org recording key, or None when ``key`` is not one."""
    match = _ORG_RECORDING_KEY.fullmatch(key)
    if match is None:
        return None
    return OrgRecordingKey(
        int(match["org_id"]), match["recording_id"], match["filename"]
    )


def is_org_recording_key(key: str, organization_id: int | None) -> bool:
    parsed = parse_org_recording_key(key)
    return (
        organization_id is not None
        and parsed is not None
        and parsed.org_id == organization_id
    )


def is_under_org_prefix(key: str, prefix: str, organization_id: int | None) -> bool:
    """True when ``key`` is ``{prefix}/{organization_id}/...`` (the trailing slash keeps org 5 out of org 50)."""
    return organization_id is not None and key.startswith(
        f"{prefix}/{organization_id}/"
    )
