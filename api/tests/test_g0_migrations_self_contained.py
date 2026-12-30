"""A migration is a frozen snapshot: it must not import application code, which keeps changing
after the revision ships (Fable review G0 #5)."""

import ast

import pytest

from api.tests._migration_sql import migration_path


@pytest.mark.parametrize(
    "revision",
    [
        "5be1d27c9a43",
        "d7e3a915c2b8",
        "a4f1c8e27b35",
        "c5e8a2d7f914",
        "e2b7c4d9a613",
        "b7d4e91c3a58",
        "b3c1d9e4f7a2",
        "d9e5b1f7c240",
        "c6f2a9d47e13",
    ],
)
def test_migration_does_not_import_application_code(revision):
    tree = ast.parse(migration_path(revision).read_text())
    imported = [
        node.module if isinstance(node, ast.ImportFrom) else alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    ]
    assert not [m for m in imported if m and m.split(".")[0] == "api"], imported
