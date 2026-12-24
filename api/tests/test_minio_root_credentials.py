"""MinIO root credentials have no default and no public example value (VOZ-N0-47, RUL-r1-12).

With no bucket policy, these credentials are what keeps the recordings private, and both
stacks publish MinIO's S3 API on the public host: a compose without them must fail closed.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILES = ("docker-compose.yaml", "deploy/hostinger/docker-compose.yaml")
HOSTINGER_COMPOSE = "deploy/hostinger/docker-compose.yaml"
HOSTINGER_EXAMPLE = ROOT / "deploy/hostinger/.env.example"
ROOT_CREDENTIALS = ("MINIO_ROOT_USER", "MINIO_ROOT_PASSWORD")
CREDENTIAL_KEYS = {*ROOT_CREDENTIALS, "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY"}
# ${VAR:?message}: compose stops when VAR is unset or empty, and substitutes nothing.
_REQUIRED_REFERENCE = re.compile(r"\$\{[A-Z_]+:\?[^}]*\}")
# Docker on Windows needs these to find its compose plugin and config; none is a secret.
PLATFORM_VARS = (
    "PATH",
    "SystemRoot",
    "ProgramFiles",
    "ProgramData",
    "USERPROFILE",
    "HOME",
    "APPDATA",
    "LOCALAPPDATA",
)


def _credential_values(compose_file: str) -> list[tuple[str, str, str]]:
    services = yaml.safe_load((ROOT / compose_file).read_text())["services"]
    return [
        (service, key, value)
        for service, spec in services.items()
        for key, value in (spec.get("environment") or {}).items()
        if key in CREDENTIAL_KEYS
    ]


@pytest.mark.parametrize("compose_file", COMPOSE_FILES)
def test_minio_credentials_are_required_references(compose_file):
    found = _credential_values(compose_file)
    assert {key for _, key, _ in found} == CREDENTIAL_KEYS, found
    for service, key, value in found:
        assert _REQUIRED_REFERENCE.fullmatch(value), (service, key, value)
        assert ":-" not in value, (service, key, value)


def test_hostinger_example_leaves_the_root_credentials_empty():
    values = dict(
        line.split("=", 1)
        for line in HOSTINGER_EXAMPLE.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#") and "=" in line
    )
    assert {name: values.get(name) for name in ROOT_CREDENTIALS} == {
        name: "" for name in ROOT_CREDENTIALS
    }


def test_hostinger_compose_without_the_credentials_refuses_to_render(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("GATED docker_missing: install Docker Compose to render the stack")
    # Compose stops at any one missing variable, in no fixed order: only the credentials may be missing.
    required = re.findall(
        r"\$\{([A-Z_]+):\?", (ROOT / HOSTINGER_COMPOSE).read_text(encoding="utf-8")
    )
    others = tmp_path / "others.env"
    others.write_text(
        "".join(f"{name}=x\n" for name in sorted({*required} - {*ROOT_CREDENTIALS}))
    )
    env = {k: os.environ[k] for k in PLATFORM_VARS if k in os.environ}
    out = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            HOSTINGER_COMPOSE,
            "--env-file",
            str(others),
            "config",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
    assert any(name in out.stderr for name in ROOT_CREDENTIALS), out.stderr
