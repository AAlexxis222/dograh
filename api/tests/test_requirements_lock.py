"""Every install of the API and Pipecat resolves to the versions of api/requirements.lock."""

import json
import re
import site
import sys
from importlib.metadata import Distribution, distributions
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
SCANNED_FOLDERS = (".devcontainer", "scripts", ".github/workflows")
# Gitignored: each developer installs their own tools here (see .devcontainer/scripts/post-create.sh).
PERSONAL_HOOK = ".devcontainer/install.local.sh"


def _project_installs(text: str, install_site: bool) -> list[str]:
    """The pip commands of a file that have to pass the lock.

    In an install site all of them do, except installing uv. Elsewhere only those of a requirements file or of
    Pipecat, because other scripts and workflows install tools of their own.
    """
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    commands = re.split(r"&&|;|\n", code.replace("\\\n", " "))
    wanted = r"\bpip3? +install\b"
    if not install_site:
        wanted += r".*(?:req(?!uests)|pipecat)"
    uv_itself = r"\binstall(?: +-\S+)* +uv(?:[=<>~!]\S*)?$"
    return [
        command
        for command in map(str.strip, commands)
        if re.search(wanted, command, re.IGNORECASE)
        and "--no-deps" not in command
        and not re.search(uv_itself, command)
    ]


def _without_lock(commands: list[str]) -> list[str]:
    return [c for c in commands if not re.search(r"\s-c \S+\.lock\s", c)]


def test_every_install_passes_the_lock():
    files = [ROOT / "api" / "Dockerfile"]
    for folder in SCANNED_FOLDERS:
        files += [
            path
            for path in (ROOT / folder).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        ]
    installs = {}
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        if name == PERSONAL_HOOK:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # a binary file, such as macOS's .DS_Store, is no script
        if commands := _project_installs(text, name in INSTALL_SITES):
            installs[name] = commands

    assert INSTALL_SITES <= installs.keys()
    unlocked = {
        name: found for name, c in installs.items() if (found := _without_lock(c))
    }
    assert unlocked == {}, "These installs do not pass -c api/requirements.lock"


@pytest.mark.parametrize(
    "command, install_site",
    [
        ("uv pip install -r api/requirements.txt", False),
        (
            "RUN --mount=type=cache,target=/c \\\n    uv pip install '/tmp/pipecat[openai]'",
            False,
        ),
        (
            "uv pip install -c /tmp/req.lock -r /tmp/req.txt && uv pip install --group /tmp/pipecat/pyproject.toml:dev",
            False,
        ),
        ("uv pip install @PipecatInstallArgs", False),
        ("pip3 install -r api/requirements.txt", False),
        ("python -m pip install -r api/requirements.txt", False),
        ("uv pip install opencv-python-headless", True),
    ],
)
def test_an_install_without_the_lock_is_found(command, install_site):
    assert len(_without_lock(_project_installs(command, install_site))) == 1


@pytest.mark.parametrize(
    "command, install_site",
    [("pip install --upgrade uv", True), ("pip install requests", False)],
)
def test_an_install_of_something_else_is_left_alone(command, install_site):
    assert _project_installs(command, install_site) == []


def test_every_install_takes_the_same_pipecat_extras():
    extras = {}
    for name in INSTALL_SITES:
        found = re.search(r"pipecat\[([^\]]+)\]", (ROOT / name).read_text("utf-8"))
        extras[name] = set(found[1].split(",")) if found else set()
    api = extras["api/Dockerfile"]

    assert api, "api/Dockerfile no longer installs Pipecat extras"
    different = {name: sorted(e ^ api) for name, e in extras.items() if e != api}
    assert different == {}, "These installs differ from api/Dockerfile in these extras"


def test_the_pipecat_pin_names_the_release_of_the_submodule():
    changelog = ROOT / "pipecat" / "CHANGELOG.md"
    if not changelog.is_file():
        pytest.skip("the pipecat submodule is not checked out")
    requirements = (ROOT / "api" / "requirements.txt").read_text("utf-8")
    pin = re.search(r"^pipecat-ai==(\S+)", requirements, re.MULTILINE)
    # Newest first, one "## [x.y.z] - date" heading per release.
    release = re.search(
        r"^## \[(\d[^\]]*)\]", changelog.read_text("utf-8"), re.MULTILINE
    )

    assert pin[1] == release[1], (
        "Move the pipecat-ai pin of api/requirements.txt to the release of the submodule and take the lock "
        "again: docs/contribution/reference.mdx"
    )


def _is_editable(dist: Distribution) -> bool:
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    return direct_url.get("dir_info", {}).get("editable", False)


@pytest.mark.skipif(sys.platform != "linux", reason="the lock is taken on Linux")
def test_installed_packages_are_the_locked_ones():
    locked = dict(line.split("==") for line in LOCK.read_text().splitlines())
    installed = {
        canonicalize_name(dist.name): dist.version
        for dist in distributions(path=site.getsitepackages())
        # The developer's own checkouts: the lock is taken with --exclude-editable.
        if not _is_editable(dist)
    }

    different = {
        name: f"installed {version}, locked {locked.get(name)}"
        for name, version in installed.items()
        if name not in NOT_LOCKED and locked.get(name) != version
    }
    assert different == {}, (
        "Run scripts/setup_requirements.sh --dev again. Take the lock again only when a dependency changed "
        "on purpose: docs/contribution/reference.mdx"
    )
