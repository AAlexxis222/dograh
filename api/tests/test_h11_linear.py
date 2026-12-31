"""The linear patterns of api/utils/h11_linear.py accept exactly what h11's own accept."""

import importlib
import itertools
import random
import re

import h11
import pytest
from h11 import _abnf, _readers

from api.utils import h11_linear

# Space, tab, a letter (also a hex digit, so it can be a chunk size), the two
# delimiters, CR, LF, NUL and a byte over 0x7f.
_SYMBOLS = (b" ", b"\t", b"a", b":", b";", b"\r", b"\n", b"\0", b"\x80")
# Openings and endings that take a random string past the first delimiter.
_HEADS = (b"", b"a:", b"a: \t", b"a;", b"a", b"a ")
_TAILS = (b"", b"\r\n", b" \r\n")


def _short_strings():
    for length in range(7):
        for symbols in itertools.product(_SYMBOLS, repeat=length):
            yield b"".join(symbols)


def _long_strings():
    rnd = random.Random(3)
    for _ in range(100_000):
        body = b"".join(rnd.choices(_SYMBOLS, k=rnd.randint(7, 40)))
        yield rnd.choice(_HEADS) + body + rnd.choice(_TAILS)


@pytest.mark.parametrize("name", ["header_field", "chunk_header"])
def test_accepts_and_rejects_the_same_as_h11(name):
    original = re.compile(getattr(_abnf, name).encode("ascii"))
    linear = getattr(_readers, f"{name}_re")
    assert linear.groupindex == original.groupindex
    accepted = 0
    for line in itertools.chain(_short_strings(), _long_strings()):
        expected, actual = original.fullmatch(line), linear.fullmatch(line)
        if expected is None:
            assert actual is None, line
        else:
            assert actual is not None and actual.groups() == expected.groups(), line
            accepted += 1
    assert accepted > 1_000


def test_h11_is_the_version_these_patterns_replace():
    assert h11.__version__ == h11_linear.PATCHED_VERSION, (
        "Check whether this h11 has the linear patterns (python-hyper/h11 pull request 233): "
        "if it does, delete api/utils/h11_linear.py and its import in api/__init__.py; if not, "
        "compare both patterns with h11/_abnf.py and h11/_readers.py and name the new version."
    )


def test_another_h11_version_is_left_alone(monkeypatch):
    monkeypatch.setattr(h11, "__version__", "0.17.0")
    monkeypatch.setattr(_readers, "header_field_re", "theirs")
    monkeypatch.setattr(_readers, "chunk_header_re", "theirs")
    importlib.reload(h11_linear)
    assert (_readers.header_field_re, _readers.chunk_header_re) == ("theirs", "theirs")
