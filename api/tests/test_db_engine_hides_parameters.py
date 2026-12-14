"""VOZ-N0-46 (d4b719337d8e): a database error's text carries no bound value of the failed statement.

SQLAlchemy writes the parameters of a failed statement into the text of its error ("[parameters: ...]") and into its
echo log. Those values are the run's initial and gathered context, its transcript and its disposition, so any log line
that interpolates the error or renders its traceback would write caller data. Every engine the application creates
passes hide_parameters=True, which closes that at the source for every log site; the driver's own message
(error.orig) is left as it is.
"""

import ast
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
ENGINE_FACTORIES = {"create_engine", "create_async_engine"}
# Test engines and the migration runner are not application engines.
OUT_OF_SCOPE_TOP_LEVEL = {"tests", "alembic", ".venv"}


def _application_python_files():
    for path in sorted(API_ROOT.rglob("*.py")):
        relative = path.relative_to(API_ROOT)
        if relative.parts[0] in OUT_OF_SCOPE_TOP_LEVEL or path.name == "conftest.py":
            continue
        yield path, relative


def _hides_parameters(call: ast.Call) -> bool:
    return any(
        keyword.arg == "hide_parameters"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in call.keywords
    )


def _factory_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def test_every_application_engine_hides_statement_parameters():
    offenders = [
        f"{relative}:{node.lineno}"
        for path, relative in _application_python_files()
        for node in ast.walk(ast.parse(path.read_text(), filename=str(relative)))
        if isinstance(node, ast.Call)
        and _factory_name(node) in ENGINE_FACTORIES
        and not _hides_parameters(node)
    ]
    assert offenders == [], f"engines created without hide_parameters=True: {offenders}"
