"""Read-only sweep: saved model configs that point at retiring or legacy models.

From the repo root (both forms work; the DB URL must use an async driver, e.g. postgresql+asyncpg://):

    DATABASE_URL=<instance> python scripts/xpand/deprecation_sweep.py --horizon-days 14
    DATABASE_URL=<instance> python -m scripts.xpand.deprecation_sweep --horizon-days 14

One line per hit: <code> where=<kind>#<id>:<path> state=<state> date=<date|none> reason=... hint=...
Exit 1 if there is a shutdown (or unstructured) hit within the horizon, 0 if there are none or only legacy ones,
2 if DATABASE_URL is missing, 3 if a row is encrypted at rest and cannot be opened (no or wrong
CREDENTIALS_MASTER_KEY): the sweep never reports a clean result for a document it could not read. The horizon must reach the shutdown date: run it with
--horizon-days >= days until the date (e.g. 14 on or after 2026-10-06 for the 2026-10-20 Cartesia shutdown);
a shorter horizon reports nothing for that model. Reuses api.services.capabilities.deprecations; nothing is written to the DB.

Models live in the catalog: model_configurations names an account (provider_connections) and settings per service, and a
workflow definition may patch them. Each such selection is read as the {provider, model} pair of the service that runs.
What the catalog replaced (_RETIRED_KEYS, MODEL_CONFIGURATION_V2, the per-user MODEL_CONFIGURATION) stays on the rows for
audit, no run reads it, and it is not swept.

Two passes per table, erring on the side of reporting: a structured walk over {provider, model} pairs (JSON
strings are decoded), and a raw-text regex built from the registry that catches what the walk cannot
interpret (a catalog selection whose provider_connection_uuid is not in provider_connections, or a non-standard
shape). Both passes match ids case-sensitively, as status_for does
(fnmatchcase). The regex ignores the provider, so a row prints as
``unstructured_hit`` only when it matches somewhere other than the model of a {provider, model} pair (or the match
cannot be located at all); a match the walk already judged with its provider is not reported twice.

Encryption at rest (VOZ-N0-24c) stores secrets as credential_box tokens, some documents whole (the org and user
model configurations), others at secret leaves. Every document goes through the app's own opener
(api/services/security/credential_documents.py) with CREDENTIALS_MASTER_KEY; an opened one runs through both
passes in Python.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # `python scripts/xpand/deprecation_sweep.py` puts scripts/xpand, not the repo root, on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from api.services.capabilities.deprecations import blocking_patterns, status_for  # noqa: E402
from api.services.configuration.registry import ServiceType, get_service_configuration
from api.services.security.credential_box import CredentialUnreadable
from api.services.security.credential_documents import unseal_document

CODE = "deprecated_model_in_use"
UNREADABLE_CODE = "deprecation_sweep_encrypted_unreadable"
UNSTRUCTURED_CODE = "unstructured_hit"
_BLOCKING = ("shutdown", "legacy")
_FAILING = ("shutdown", "unstructured")   # exit 1; legacy alone only prints
_ROLES = frozenset(service_type.name.lower() for service_type in ServiceType)
# Inline model settings of a workflow, retired by the catalog.
_RETIRED_KEYS = frozenset({"model_overrides", "model_configuration_v2_override"})


@dataclass(frozen=True)
class Hit:
    kind: str
    row_id: int
    path: str
    provider: str
    model: str
    state: str
    reason: str
    hint: str
    date: dt.date | None = None


def _decode(value: Any) -> Any:
    """JSON objects/arrays stored as strings (possibly several layers deep) become Python values."""
    for _ in range(4):  # bounded: each pass peels one layer of encoding
        if not (isinstance(value, str) and value.lstrip()[:1] in ('{', '[', '"')):
            break
        try:
            value = json.loads(value)
        except ValueError:
            break
    return value


def _service_pair(role: str, provider: str, settings: dict[str, Any]) -> dict[str, Any]:
    """The settings with the provider id and the model of the service that runs them: an account serves several roles,
    each under its own id (openai, openai_realtime), and a model left out is the default of the service."""
    service = get_service_configuration(ServiceType[role.upper()], provider)
    if service is None:
        return {**settings, "provider": provider}
    runs_as = service.model_fields["provider"].default
    pair = {**settings, "provider": getattr(runs_as, "value", runs_as)}
    if "model" in service.model_fields:
        pair.setdefault("model", service.model_fields["model"].get_default(call_default_factory=True))
    return pair


def _with_service_pairs(doc: Any, providers: Mapping[str, str], role: str = "llm") -> Any:
    """The document with each catalog selection ({provider_connection_uuid, settings}) as its {provider, model} pair.
    A selection sits under its role, or in a fallback rule, which is always an LLM. One whose account is not in
    ``providers`` stays as it is, for the text pass."""
    doc = _decode(doc)
    if isinstance(doc, list):
        return [_with_service_pairs(child, providers, role) for child in doc]
    if not isinstance(doc, dict):
        return doc
    provider = providers.get(str(doc.get("provider_connection_uuid")))
    if provider is not None:
        return _service_pair(role, provider, doc.get("settings") or {})
    return {
        key: _with_service_pairs(child, providers, key if key in _ROLES else role)
        for key, child in doc.items()
    }


def _as_read(doc: Any, providers: Mapping[str, str]) -> Any:
    """A stored document as a run reads it: without the retired inline keys, its catalog selections as pairs."""
    doc = _decode(doc)
    if isinstance(doc, dict):
        doc = {key: child for key, child in doc.items() if key not in _RETIRED_KEYS}
    return _with_service_pairs(doc, providers)


def _is_pair(doc: Any) -> bool:
    return isinstance(doc, dict) and isinstance(doc.get("provider"), str) and isinstance(doc.get("model"), str)


def _service_refs(doc: Any, path: str = "") -> Iterator[tuple[str, str, str]]:
    """Yield (path, provider, model) for every dict carrying both strings, pairs nested inside a pair included.

    Shape-agnostic on purpose: the same {provider, model} leaf sits under the roles of a catalog configuration,
    under model_configuration_override and in voicemail_detection. A catalog selection whose
    provider_connection_uuid is not in provider_connections never becomes a pair: the text pass reports it.
    """
    doc = _decode(doc)
    if isinstance(doc, dict):
        if _is_pair(doc):
            yield path, doc["provider"], doc["model"]
        for key, child in doc.items():
            yield from _service_refs(child, f"{path}.{key}" if path else str(key))
    elif isinstance(doc, list):
        for i, child in enumerate(doc):
            yield from _service_refs(child, f"{path}[{i}]")


def _unpaired_strings(doc: Any) -> Iterator[str]:
    """Every key and string of the document except the model of a {provider, model} pair, which status_for judges."""
    doc = _decode(doc)
    if isinstance(doc, str):
        yield doc
    elif isinstance(doc, dict):
        paired = _is_pair(doc)
        for key, child in doc.items():
            yield str(key)
            if not (paired and key == "model"):
                yield from _unpaired_strings(child)
    elif isinstance(doc, list):
        for child in doc:
            yield from _unpaired_strings(child)


def _explained_by_pairs(doc: Any, pattern: str) -> bool:
    """True when the regex matches the document only at models of {provider, model} pairs, and at one at least."""
    return not any(_text_hit(pattern, s) for s in _unpaired_strings(doc)) and any(
        _text_hit(pattern, m) for _, _, m in _service_refs(doc)
    )


def find_deprecated_usage(
    docs: Iterable[tuple[str, int, Any]], *, today: dt.date, horizon_days: int
) -> list[Hit]:
    """Models that are shutdown/legacy once ``horizon_days`` have passed."""
    at = today + dt.timedelta(days=horizon_days)
    hits = []
    for kind, row_id, doc in docs:
        for path, provider, model in _service_refs(doc):
            status = status_for(provider, model, today=at)
            if status.state in _BLOCKING:
                hits.append(Hit(kind, row_id, path, provider, model, status.state, status.reason, status.hint, status.date))
    return hits


def build_text_regex(patterns: Iterable[str]) -> str:
    """Regex (case-sensitive like status_for) matching a quoted JSON string equal to a pattern.

    ``\\*"`` tolerates the backslashes of JSON nested inside JSON strings; ``*`` in a pattern spans any non-quote run.
    """
    alternatives = []
    for pattern in patterns:
        if "?" in pattern or "[" in pattern:
            raise ValueError(f"unsupported glob syntax in deprecations.yaml pattern: {pattern!r}")
        alternatives.append('[^"\\\\]*'.join(re.escape(part) for part in pattern.split("*")))
    if not alternatives:
        raise ValueError("no patterns to build a text regex from")
    return '\\\\*"(' + "|".join(alternatives) + ')\\\\*"'


def _text_hit(pattern: str, value: Any) -> bool:
    """The text regex searched in the JSON text of ``value``. Every text pass calls it, so the match rule lives here."""
    return re.search(pattern, json.dumps(value)) is not None


def with_unstructured(
    hits: list[Hit], text_rows: Iterable[tuple[str, int]], docs: Iterable[tuple[str, int, Any]], pattern: str
) -> list[Hit]:
    """Add an ``unstructured`` hit for each (kind, row_id) the text regex found, unless the structured walk already
    reported it as shutdown or every regex match in it is the model of a {provider, model} pair (judged there with
    its provider). A legacy-only structured hit must not hide a provider-less retiring model in the same row, and a
    row the regex marked whose document is missing, or where no match can be located, stays unstructured."""
    seen = {(h.kind, h.row_id) for h in hits if h.state == "shutdown"}
    by_row = {(kind, row_id): doc for kind, row_id, doc in docs}
    extra = [
        Hit(kind, row_id, "<raw-json-text>", "?", "?", "unstructured",
            "a retiring model id appears in the row outside any {provider, model} pair",
            "open the full row; likely a catalog selection whose provider_connection_uuid is not in "
            "provider_connections, or a non-standard shape")
        for kind, row_id in sorted(set(text_rows) - seen)
        if (kind, row_id) not in by_row or not _explained_by_pairs(by_row[(kind, row_id)], pattern)
    ]
    return hits + extra


def format_hit(hit: Hit) -> str:
    code = UNSTRUCTURED_CODE if hit.state == "unstructured" else CODE
    date = hit.date.isoformat() if hit.date else "none"
    return f"{code} where={hit.kind}#{hit.row_id}:{hit.path} state={hit.state} date={date} reason={hit.reason} hint={hit.hint}"


@dataclass(frozen=True)
class Source:
    kind: str
    table: str
    column: str
    where: str = ""


# The versions a run can start on: the draft, the published ones, and every version a campaign of the organization pins
# in its traffic split, by the rule of the catalog backfill (b3c1d9e4f7a2, _LEGACY_ROWS_SQL). The other archived ones
# are not read.
_DEFINITIONS_IN_USE = """
WHERE status IN ('draft', 'published')
   OR ((SELECT w.organization_id FROM workflows w WHERE w.id = workflow_definitions.workflow_id),
       to_jsonb(workflow_definitions.id)) IN (
       SELECT c.organization_id, pins.definition_id
       FROM campaigns c
       CROSS JOIN LATERAL jsonb_path_query(
           c.orchestrator_metadata::jsonb,
           '$.traffic_split.variants[*].workflow_definition_id'
       ) AS pins(definition_id))
"""

_SOURCES = (
    Source("workflow", "workflows", "workflow_configurations", "WHERE released_definition_id IS NOT NULL"),
    Source("workflow_definition", "workflow_definitions", "workflow_configurations", _DEFINITIONS_IN_USE),
    Source("workflow_definition_json", "workflow_definitions", "workflow_json", _DEFINITIONS_IN_USE),
    Source("workflow_template", "workflow_templates", "template_json"),
    Source("model_configuration", "model_configurations", "configuration", "WHERE is_active"),
    Source("org", "organization_configurations", "value", "WHERE key <> 'MODEL_CONFIGURATION_V2'"),
    Source("user_config", "user_configurations", "configuration", "WHERE key <> 'MODEL_CONFIGURATION'"),
)


async def _load_rows(database_url: str, pattern: str) -> tuple[list[tuple[str, int, Any]], list[tuple[str, int]]]:
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(database_url)
    docs: list[tuple[str, int, Any]] = []
    text_rows: list[tuple[str, int]] = []
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            accounts = await conn.execute(text("SELECT uuid, provider FROM provider_connections"))
            providers = {uuid: provider for uuid, provider in accounts}
            for s in _SOURCES:  # identifiers come from the constant above
                sql = text(f"SELECT id, {s.column} FROM {s.table} {s.where}")
                for row_id, stored in await conn.execute(sql):
                    doc = _as_read(stored, providers)
                    docs.append((s.kind, row_id, doc))
                    if _text_hit(pattern, doc):
                        text_rows.append((s.kind, row_id))
    finally:
        await engine.dispose()
    return docs, text_rows


def open_encrypted_rows(
    docs: list[tuple[str, int, Any]], text_rows: list[tuple[str, int]], pattern: str
) -> tuple[list[tuple[str, int, Any]], list[tuple[str, int]], list[str]]:
    """Open every token a document holds, whole or at a secret leaf, with the app's own rule
    (api/services/security/credential_documents.py); the text regex runs on each opened JSON. Returns the docs, the
    text rows and one B0-28 line per document that could not be opened."""
    tables = {s.kind: s for s in _SOURCES}
    opened, rows, unreadable = [], list(text_rows), []
    for kind, row_id, doc in docs:
        source = tables[kind]
        stored = _decode(doc)
        try:
            plain = unseal_document(source.table, row_id, source.column, stored)
        except CredentialUnreadable as e:
            unreadable.append(
                f"{UNREADABLE_CODE} where={kind}#{row_id} reason=the document is encrypted at rest and "
                f"cannot be opened ({e.reason}) hint=run the sweep with the CREDENTIALS_MASTER_KEY of this database"
            )
            continue
        if plain is stored:  # no token: _load_rows already ran the text regex on the document
            opened.append((kind, row_id, doc))
            continue
        opened.append((kind, row_id, plain))
        if _text_hit(pattern, plain):
            rows.append((kind, row_id))
    return opened, rows, unreadable


def _utc_today(clock: Callable[..., dt.datetime] = dt.datetime.now) -> dt.date:
    return clock(dt.timezone.utc).date()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon-days", type=int, default=14)
    args = parser.parse_args(argv)
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("deprecation_sweep_no_database where=env:DATABASE_URL reason=variable not set hint=export DATABASE_URL (read-only access is enough)")
        return 2
    today = _utc_today()
    pattern = build_text_regex(blocking_patterns(today=today + dt.timedelta(days=args.horizon_days)))
    docs, text_rows = asyncio.run(_load_rows(database_url, pattern))
    docs, text_rows, unreadable = open_encrypted_rows(docs, text_rows, pattern)
    hits = find_deprecated_usage(docs, today=today, horizon_days=args.horizon_days)
    hits = with_unstructured(hits, text_rows, docs, pattern)
    for hit in hits:
        print(format_hit(hit))
    for line in unreadable:
        print(line)
    if unreadable:
        return 3
    return 1 if any(h.state in _FAILING for h in hits) else 0


if __name__ == "__main__":
    sys.exit(main())
