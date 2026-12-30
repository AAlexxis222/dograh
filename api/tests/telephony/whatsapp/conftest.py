"""Skips this folder: its tests were written for a registered provider."""

from pathlib import Path

import pytest

from api.tests.telephony.whatsapp import WHATSAPP_OFF

_HERE = Path(__file__).parent


def pytest_collection_modifyitems(items):
    # The hook receives the whole session's items, not only this folder's.
    for item in items:
        if item.path.is_relative_to(_HERE):
            item.add_marker(pytest.mark.skip(reason=WHATSAPP_OFF))
