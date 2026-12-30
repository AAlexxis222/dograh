"""Architecture guard for the import boundaries of the turn engines.

Turn engines must be buildable in parallel, so none may depend on a provider, on
the call runtime or on another engine.
"""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PIPECAT = Path("api/services/pipecat")
TURNS = PIPECAT / "turns"
ENGINES = PIPECAT / "engines"  # One directory per engine; not there yet.
REALTIME_DIR = PIPECAT / "realtime"
SERVICE_FACTORY = PIPECAT / "service_factory.py"
TESTS = Path("api/tests")

REALTIME = "api.services.pipecat.realtime"
PROVIDERS_AND_CALL_RUNTIME = (
    "pipecat.services",
    "api.services.pipecat.service_factory",
    "api.services.pipecat.run_pipeline",
    REALTIME,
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


def _violations(source: str, path: Path, forbidden: tuple[str, ...]) -> list[str]:
    return [
        f"{path.as_posix()}:{line}: {name}"
        for line, name in _imported_names(source, path)
        if any(_is_within(name, module) for module in forbidden)
    ]


def provider_violations(source: str, path: Path) -> list[str]:
    """Rule for a file of `turns/` or `engines/`."""
    return _violations(source, path, PROVIDERS_AND_CALL_RUNTIME)


def cross_engine_violations(source: str, path: Path, engines: set[str]) -> list[str]:
    """Rule for a file of `engines/<engine>/`."""
    own = path.relative_to(ENGINES).parts[0]
    package = ".".join(ENGINES.parts)
    others = tuple(f"{package}.{engine}" for engine in engines - {own})
    return _violations(source, path, others)


def realtime_violations(source: str, path: Path) -> list[str]:
    """Rule for any file of the API that is not a test."""
    if path == SERVICE_FACTORY or path.is_relative_to(REALTIME_DIR):
        return []
    return _violations(source, path, (REALTIME,))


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


def test_turn_code_imports_no_provider_nor_call_runtime():
    directories = [TURNS]
    if (REPO_ROOT / ENGINES).exists():
        directories.append(ENGINES)

    violations = [
        violation
        for directory in directories
        for violation in _scan(_python_files(directory), provider_violations)
    ]

    assert violations == [], (
        f"Turn code must not depend on providers or on the call runtime: {violations}"
    )


def test_engines_do_not_import_each_other():
    if not (REPO_ROOT / ENGINES).exists():
        pytest.skip(f"{ENGINES.as_posix()} does not exist yet")
    engines = {path.name for path in (REPO_ROOT / ENGINES).iterdir() if path.is_dir()}

    violations = _scan(
        [path for engine in engines for path in _python_files(ENGINES / engine)],
        lambda source, path: cross_engine_violations(source, path, engines),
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
    ],
)
def test_provider_rule_sees_a_forbidden_import(source):
    assert provider_violations(source, TURNS / "probe.py")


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
