"""Architecture guard: workflow configuration is read through the cascade.

After the cascade, runtime code reads the run's frozen effective document
(``run_config_with_credentials`` / ``get_workflow_run_config_without_credentials``). Reading
``.workflow_configurations`` (however it is spelled) or
``get_definition_configurations_with_owner(`` anywhere
else lets a draft, the legacy workflow column, or a live organization edit
change a running call. Editor surfaces that manage the stored document are
whitelisted explicitly.

Known blind spots of the creator guard, both matched by name at the call site:
a creator reached through an alias or a ``functools.partial`` is invisible to
it, and so is one added inside ``api/db/`` (skipped as non-runtime). Every
creator in the tree today calls ``create_workflow_run`` directly from a service
or a route.
"""

import ast
import re
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
NON_RUNTIME_TOP_LEVEL = {"alembic", "db", "tests"}
STORED_DOCUMENT_SURFACES = {
    Path("routes/workflow.py"),  # GET/PUT/versions/publish of the stored document
    Path("services/configuration/cascade.py"),
    Path(
        "services/configuration/ai_model_configuration.py"
    ),  # v2 sweep rewrites stored docs
    Path("services/workflow/duplicate.py"),  # copies the stored sparse document
    Path("services/workflow/run_creation.py"),
    Path(
        "services/workflow/configuration_policy.py"
    ),  # reads stored draft/published to build the effective
    Path("conftest.py"),
}
# Negative lookbehind: ``api.schemas.workflow_configurations`` imports are not reads.
READ_PATTERN = re.compile(
    r"(?<!schemas)\.workflow_configurations\b"
    # The same read spelled dynamically: getattr(x, "workflow_configurations")
    # or x["workflow_configurations"], in either quote style.
    r"|[\[(,]\s*[\"']workflow_configurations[\"']"
    r"|get_definition_configurations_with_owner\("
)

# VOZ-SYNC-R1: the models of a call come from the catalog, and the binding to it is read from the stored
# definition. The functions that take that binding may read the document; every other function of the same file
# (``AgentRuntimeFactory.populate`` among them) stays guarded.
MODEL_BINDING_READER = "get_workflow_model_override"

# The live cascade (organization defaults read now) is resolved only where a run's document is
# being built: everything else reads the run's frozen copy.
LIVE_CASCADE_CALLERS = {
    Path("services/configuration/cascade.py"),  # defines it
    Path("services/workflow/run_creation.py"),  # freezes it at run creation
    Path("services/quota_service.py"),  # pre-run check, before any run exists
    Path("services/pipecat/agent_runtime_factory.py"),  # transfer destination
    Path("services/workflow/prompt_preview.py"),  # prewarm at publish, before any run
    Path("services/workflow/prompt_replay.py"),  # tries a definition out, no run
}
LIVE_CASCADE_PATTERN = re.compile(r"\bload_effective_workflow_configurations\(")


def _python_files(*, exclude_stored_document_surfaces: bool):
    """Yield every runtime .py file under the API root.

    Both guards skip the non-runtime top-level dirs (migrations, the db
    layer, and the test suite itself) and __pycache__. Only the read guard
    also skips STORED_DOCUMENT_SURFACES: those files legitimately read the
    stored document to build or edit it. The creator guard must NOT use that
    whitelist — routes/workflow.py, run_creation.py and conftest.py all
    contain (or could contain) a `create_workflow_run(` call that must still
    be checked.
    """
    for path in API_ROOT.rglob("*.py"):
        relative = path.relative_to(API_ROOT)
        if relative.parts[0] in NON_RUNTIME_TOP_LEVEL:
            continue
        if "__pycache__" in relative.parts:
            continue
        if exclude_stored_document_surfaces and relative in STORED_DOCUMENT_SURFACES:
            continue
        yield path, relative


def _callee_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _model_binding_reader_lines(source: str) -> set[int]:
    """The lines of every function that calls ``MODEL_BINDING_READER``."""
    lines: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            isinstance(child, ast.Call) and _callee_name(child) == MODEL_BINDING_READER
            for child in ast.walk(node)
        ):
            lines.update(range(node.lineno, node.end_lineno + 1))
    return lines


def _stored_document_reads(source: str) -> list[tuple[int, str]]:
    reads = [
        (number, line.strip())
        for number, line in enumerate(source.splitlines(), 1)
        if READ_PATTERN.search(line) and not line.lstrip().startswith("#")
    ]
    if not reads:
        return []
    exempt = _model_binding_reader_lines(source)
    return [(number, line) for number, line in reads if number not in exempt]


def test_runtime_reads_workflow_configuration_only_through_the_cascade():
    violations = [
        f"{relative}:{number}: {line}"
        for path, relative in _python_files(exclude_stored_document_surfaces=True)
        for number, line in _stored_document_reads(path.read_text(encoding="utf-8"))
    ]
    assert violations == [], (
        "read the run's frozen configuration (run_config_with_credentials / "
        f"get_workflow_run_config_without_credentials) instead: {violations}"
    )


def test_the_model_binding_exemption_covers_a_function_not_its_file():
    source = (
        "def binding(definition):\n"
        "    return get_workflow_model_override(definition.workflow_configurations)\n"
        "def populate(definition):\n"
        "    return definition.workflow_configurations\n"
    )
    assert _stored_document_reads(source) == [
        (4, "return definition.workflow_configurations")
    ]


def test_every_run_creator_freezes_the_effective_configuration():
    missing = []
    for path, relative in _python_files(exclude_stored_document_surfaces=False):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _callee_name(node) != "create_workflow_run":
                continue
            if not any(kw.arg == "effective_configurations" for kw in node.keywords):
                missing.append(f"{relative}:{node.lineno}")
    assert missing == [], (
        f"create_workflow_run without effective_configurations=: {missing}"
    )


def test_only_known_callers_resolve_the_live_cascade():
    violations = [
        f"{relative}:{number}: {line.strip()}"
        for path, relative in _python_files(exclude_stored_document_surfaces=False)
        if relative not in LIVE_CASCADE_CALLERS
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if LIVE_CASCADE_PATTERN.search(line) and not line.lstrip().startswith("#")
    ]
    assert violations == [], (
        "a running call reads the run's frozen configuration (run_config_with_credentials "
        f"/ get_workflow_run_config_without_credentials), not the live cascade: {violations}"
    )


# A run's frozen configuration (``workflow_runs.effective_configurations``) holds credential references
# (credential_refs.py). It is read through two seams only: ``run_config_without_credentials`` / ``get_workflow_run_config_without_credentials``
# (credentials left as stored) and ``run_config_with_credentials`` (credentials resolved, fail closed). A reader that
# goes around them would hand a provider a reference string as a key, or skip the fail-closed check.
RUN_SNAPSHOT_SEAMS = {
    Path("services/configuration/cascade.py"),  # the two ORM seams
    Path("db/workflow_run_client.py"),  # writes the column; the column-select seam
    Path("db/models.py"),  # declares the column
    Path("routes/workflow.py"),  # run detail: the stored document, masked
    Path("services/security/secret_surfaces.py"),  # names the column
    Path(
        "services/configuration/credential_refs.py"
    ),  # names the column in an error's ``where``
}
# ``run_inputs.effective_configurations`` is what a creator passes to create_workflow_run (already references).
RUN_SNAPSHOT_READ = re.compile(
    r"(?<!run_inputs)\.effective_configurations\b|[\"']effective_configurations[\"']"
)


def test_run_snapshot_is_read_only_through_the_two_seams():
    violations = []
    for path in API_ROOT.rglob("*.py"):
        relative = path.relative_to(API_ROOT)
        if relative.parts[0] in {"alembic", "tests"} or "__pycache__" in relative.parts:
            continue
        if relative in RUN_SNAPSHOT_SEAMS:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if RUN_SNAPSHOT_READ.search(line) and not line.lstrip().startswith("#"):
                violations.append(f"{relative}:{number}: {line.strip()}")
    assert violations == [], (
        "read a run's configuration through run_config_without_credentials / get_workflow_run_config_without_credentials "
        f"or run_config_with_credentials: {violations}"
    )
