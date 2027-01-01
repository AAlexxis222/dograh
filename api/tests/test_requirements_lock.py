"""Every install of the API and Pipecat resolves to the versions of api/requirements.lock."""

import re
import site
import sys
from importlib.metadata import distributions
from pathlib import Path

import pytest
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "api" / "requirements.lock"
# The submodule fixes pipecat-ai, requirements.txt pins noveum-trace by hash, and pip comes with the environment.
NOT_LOCKED = {"pipecat-ai", "noveum-trace", "pip"}
INSTALL_SITES = {
    "api/Dockerfile",
    ".devcontainer/Dockerfile",
    "scripts/setup_requirements.sh",
    "scripts/setup_requirements.ps1",
    "scripts/setup_pipecat.sh",
}


def _project_installs(text: str) -> list[str]:
    """The pip commands that install the API requirements or Pipecat with their dependencies."""
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    commands = re.split(r"&&|;|\n", code.replace("\\\n", " "))
    return [
        command.strip()
        for command in commands
        if re.search(r"\bpip install\b.*(?:req|pipecat)", command, re.IGNORECASE)
        and "--no-deps" not in command
    ]


def _without_lock(commands: list[str]) -> list[str]:
    return [c for c in commands if not re.search(r"\s-c \S+\.lock\s", c)]


def test_every_install_passes_the_lock():
    files = [ROOT / "api" / "Dockerfile"]
    for folder in (ROOT / ".devcontainer", ROOT / "scripts"):
        files += [
            path
            for path in folder.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        ]
    installs = {
        path.relative_to(ROOT).as_posix(): commands
        for path in files
        if (commands := _project_installs(path.read_text(encoding="utf-8")))
    }

    assert INSTALL_SITES <= installs.keys()
    unlocked = {
        name: found for name, c in installs.items() if (found := _without_lock(c))
    }
    assert unlocked == {}, "These installs do not pass -c api/requirements.lock"


@pytest.mark.parametrize(
    "command",
    [
        "uv pip install -r api/requirements.txt",
        "RUN --mount=type=cache,target=/c \\\n    uv pip install '/tmp/pipecat[openai]'",
        "uv pip install -c /tmp/req.lock -r /tmp/req.txt && uv pip install --group /tmp/pipecat/pyproject.toml:dev",
        "uv pip install @PipecatInstallArgs",
    ],
)
def test_an_install_without_the_lock_is_found(command):
    assert len(_without_lock(_project_installs(command))) == 1


def test_every_install_takes_the_same_pipecat_extras():
    extras = {}
    for name in INSTALL_SITES:
        found = re.search(r"pipecat\[([^\]]+)\]", (ROOT / name).read_text("utf-8"))
        extras[name] = set(found[1].split(",")) if found else set()
    api = extras["api/Dockerfile"]

    assert api, "api/Dockerfile no longer installs Pipecat extras"
    different = {name: sorted(e ^ api) for name, e in extras.items() if e != api}
    assert different == {}, "These installs differ from api/Dockerfile in these extras"


@pytest.mark.skipif(sys.platform != "linux", reason="the lock is taken on Linux")
def test_installed_packages_are_the_locked_ones():
    locked = dict(line.split("==") for line in LOCK.read_text().splitlines())
    installed = {
        canonicalize_name(dist.name): dist.version
        for dist in distributions(path=site.getsitepackages())
    }

    different = {
        name: f"installed {version}, locked {locked.get(name)}"
        for name, version in installed.items()
        if name not in NOT_LOCKED and locked.get(name) != version
    }
    assert different == {}, "Take the lock again: docs/contribution/reference.mdx"
