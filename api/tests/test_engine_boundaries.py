"""Architecture guard for the import boundaries of the turn engines.

Turn engines must be buildable in parallel, so none may depend on a provider, on
the call runtime or on another engine. Turn code therefore imports only the standard
library and what is listed here as allowed, and engines do not import each other.
"""

import ast
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPECAT = Path("api/services/pipecat")
TURNS = PIPECAT / "turns"
ENGINES = PIPECAT / "engines"  # One directory per engine; no engine yet.
REALTIME_DIR = PIPECAT / "realtime"
SERVICE_FACTORY = PIPECAT / "service_factory.py"
TESTS = Path("api/tests")

REALTIME = "api.services.pipecat.realtime"
# What turn code may import besides the standard library.
TURN_CODE_ALLOWED = (
    "loguru",
    "pipecat.audio",
    "pipecat.frames",
    "pipecat.processors",
    "pipecat.turns",
    "pipecat.utils",
    "api.schemas",
    "api.services.pipecat.turns",
    "api.services.pipecat.engines",
    "api.services.workflow.voz_bug_18",  # Turn-start mapping; it imports nothing.
)


def _imported_names(source: str, path: Path):
    """Yield (line, dotted name) for every import, relative forms made absolute.

    A `from` import yields `module.name`, so `from package import module` counts
    as an import of that module.
    """
    package = path.parent.parts
    for node in ast.walk(ast.parse(source, filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = list(package[: len(package) - node.level + 1]) if node.level else []
            if node.module:
                base.append(node.module)
            for alias in node.names:
                yield node.lineno, ".".join([*base, alias.name])


def _is_within(name: str, module: str) -> bool:
    return name == module or name.startswith(f"{module}.")


def _is_within_any(name: str, modules: tuple[str, ...]) -> bool:
    return any(_is_within(name, module) for module in modules)


def _violations(
    source: str, path: Path, is_forbidden: Callable[[str], bool]
) -> list[str]:
    return [
        f"{path.as_posix()}:{line}: {name}"
        for line, name in _imported_names(source, path)
        if is_forbidden(name)
    ]


def _is_foreign_to_turn_code(name: str) -> bool:
    standard = name.split(".")[0] in sys.stdlib_module_names
    return not standard and not _is_within_any(name, TURN_CODE_ALLOWED)


def turn_code_violations(source: str, path: Path) -> list[str]:
    """Rule for a file of `turns/` or `engines/`."""
    return _violations(source, path, _is_foreign_to_turn_code)


def cross_engine_violations(source: str, path: Path, engines: set[str]) -> list[str]:
    """Rule for a file of `engines/<engine>/`."""
    own = path.relative_to(ENGINES).parts[0]
    package = ".".join(ENGINES.parts)
    others = tuple(f"{package}.{engine}" for engine in engines - {own})
    return _violations(source, path, lambda name: _is_within_any(name, others))


def realtime_violations(source: str, path: Path) -> list[str]:
    """Rule for any file of the API that is not a test."""
    if path == SERVICE_FACTORY or path.is_relative_to(REALTIME_DIR):
        return []
    return _violations(source, path, lambda name: _is_within(name, REALTIME))


def _python_files(directory: Path) -> list[Path]:
    return [
        path.relative_to(REPO_ROOT)
        for path in (REPO_ROOT / directory).rglob("*.py")
        if ".venv" not in path.parts
    ]


def _scan(files: list[Path], rule) -> list[str]:
    assert files, "The rule found no file to look at"
    return [
        violation
        for path in files
        for violation in rule((REPO_ROOT / path).read_text(encoding="utf-8"), path)
    ]


def test_turn_code_imports_only_what_is_listed():
    directories = [TURNS]
    if _python_files(ENGINES):
        directories.append(ENGINES)

    violations = [
        violation
        for directory in directories
        for violation in _scan(_python_files(directory), turn_code_violations)
    ]

    assert violations == [], (
        "Turn code may import only the standard library and TURN_CODE_ALLOWED: "
        f"{violations}"
    )


def test_engines_do_not_import_each_other():
    # An engine is a directory with source in it: an ignored __pycache__ that another
    # branch left behind is not one.
    files = [
        path
        for path in _python_files(ENGINES)
        if len(path.relative_to(ENGINES).parts) > 1
    ]
    if not files:
        pytest.skip(f"there is no engine under {ENGINES.as_posix()} yet")
    engines = {path.relative_to(ENGINES).parts[0] for path in files}

    violations = _scan(
        files, lambda source, path: cross_engine_violations(source, path, engines)
    )

    assert violations == [], f"An engine must not import another: {violations}"


def test_only_the_service_factory_imports_realtime():
    files = [
        path
        for path in _python_files(Path("api"))
        if not path.is_relative_to(TESTS) and not path.is_relative_to(REALTIME_DIR)
    ]

    violations = _scan(files, realtime_violations)

    assert violations == [], (
        f"Only {SERVICE_FACTORY.as_posix()} may import {REALTIME}: {violations}"
    )


@pytest.mark.parametrize(
    "source",
    [
        "from pipecat.services.openai.llm import OpenAILLMService",
        "def build():\n    import api.services.pipecat.run_pipeline",
        "from ..service_factory import create_llm_service",
        "from api.services.pipecat import realtime",
        "from api.services.pipecat import murf_tts",
        "from api.services.pipecat.pipeline_builder import build_pipeline",
        "import openai",
        "from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter",
        "import pipecat.serializers.twilio",
        "from pipecat.transports.daily.transport import DailyTransport",
        "from pipecat.workers.runner import WorkerRunner",
    ],
)
def test_turn_code_rule_sees_a_forbidden_import(source):
    assert turn_code_violations(source, TURNS / "probe.py")


@pytest.mark.parametrize(
    "source",
    [
        "import asyncio",
        "from loguru import logger",
        "from pipecat.audio.vad.silero import SileroVADAnalyzer",
        "from pipecat.frames.frames import Frame",
        "from pipecat.processors.frame_processor import FrameProcessor",
        "from pipecat.turns.user_start import MinWordsUserTurnStartStrategy",
        "from pipecat.utils.time import time_now_iso8601",
        "from api.schemas.turn_configuration import TurnConfiguration",
        "from api.services.workflow.voz_bug_18 import resolve_turn_start",
        "from .frames import TranscriptionReplaceFrame",
        "from api.services.pipecat.engines import contract",
    ],
)
def test_turn_code_rule_lets_an_allowed_import_through(source):
    assert turn_code_violations(source, TURNS / "probe.py") == []


@pytest.mark.parametrize(
    "source",
    [
        "from api.services.pipecat.engines.beta.core import Engine",
        "def build():\n    import api.services.pipecat.engines.beta",
        "from ..beta import core",
        "from api.services.pipecat.engines import beta",
    ],
)
def test_cross_engine_rule_sees_a_forbidden_import(source):
    path = ENGINES / "alpha" / "probe.py"

    assert cross_engine_violations(source, path, {"alpha", "beta"})


@pytest.mark.parametrize(
    "source",
    [
        "import api.services.pipecat.realtime.openai_live",
        "def build():\n    from api.services.pipecat.realtime import openai_live",
        "from .realtime import openai_live",
        "from api.services.pipecat import realtime",
    ],
)
def test_realtime_rule_sees_a_forbidden_import(source):
    assert realtime_violations(source, PIPECAT / "probe.py")
