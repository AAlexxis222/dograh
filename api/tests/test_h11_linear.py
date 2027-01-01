"""The linear patterns of api/utils/h11_linear.py accept exactly what h11's own accept."""

import importlib
import itertools
import json
import random
import re
import subprocess
import sys
from pathlib import Path

import h11
import pytest
from h11 import _abnf, _readers

from api.utils import h11_linear

REPO_ROOT = Path(__file__).resolve().parents[2]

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


def _fresh_python(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_importing_the_application_installs_the_patterns():
    """In a process of its own: this file imports h11_linear itself, a server process does not."""
    done = _fresh_python(
        "-c",
        "import api\n"
        "from h11 import _abnf, _readers\n"
        "print(_readers.header_field_re.pattern != _abnf.header_field.encode('ascii'),\n"
        "      _readers.chunk_header_re.pattern != _abnf.chunk_header.encode('ascii'))",
    )
    assert done.stdout.split() == ["True", "True"], done.stderr


def test_the_durations_are_rendered_without_h11():
    """An operator renders them with the host's own Python, which has none of the packages of the application."""
    done = _fresh_python("-E", "-S", "-m", "scripts.xpand.render_durations")
    assert done.returncode == 0, done.stderr
    assert "CELL_STOP_GRACE_S" in json.loads(done.stdout)["env"]


def test_h11_is_the_version_these_patterns_replace():
    assert h11.__version__ == h11_linear.PATCHED_VERSION, (
        "Check whether this h11 has the linear patterns (python-hyper/h11 pull request 233): "
        "if it does, delete api/utils/h11_linear.py and its import in api/__init__.py; if not, "
        "compare both patterns with h11/_abnf.py and h11/_readers.py and name the new version. Either "
        "way the h11 line of api/requirements.txt changes in the same commit."
    )


def test_another_h11_version_is_left_alone(monkeypatch):
    monkeypatch.setattr(h11, "__version__", "0.17.0")
    monkeypatch.setattr(_readers, "header_field_re", "theirs")
    monkeypatch.setattr(_readers, "chunk_header_re", "theirs")
    importlib.reload(h11_linear)
    assert (_readers.header_field_re, _readers.chunk_header_re) == ("theirs", "theirs")


def test_a_release_without_the_private_modules_is_left_alone(monkeypatch):
    monkeypatch.setattr(h11, "__version__", "0.17.0")
    for name in ("_abnf", "_readers"):
        monkeypatch.delattr(h11, name)
        monkeypatch.setitem(sys.modules, f"h11.{name}", None)
    importlib.reload(h11_linear)


def test_an_h11_that_lacks_a_dependency_of_its_own_is_not_taken_as_missing(
    monkeypatch, tmp_path
):
    (tmp_path / "h11.py").write_text("import dependency_of_h11\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "h11")
    with pytest.raises(ModuleNotFoundError, match="dependency_of_h11"):
        importlib.reload(h11_linear)
