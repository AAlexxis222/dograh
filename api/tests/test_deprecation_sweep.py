import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from api.services.capabilities.deprecations import blocking_patterns, status_for
from scripts.xpand import deprecation_sweep as sweep
from scripts.xpand.deprecation_sweep import (
    build_text_regex,
    find_deprecated_usage,
    format_hit,
    with_unstructured,
)

TODAY = dt.date(2026, 10, 6)
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_finds_saved_model_in_published_workflow_docs():
    docs = [
        ("workflow", 7771, {"tts": {"provider": "cartesia", "model": "sonic-2"}}),
        ("org", 3, {"tts": {"provider": "cartesia", "model": "sonic-3.6"}}),
    ]
    hits = find_deprecated_usage(docs, today=dt.date(2026, 10, 6), horizon_days=14)
    assert [(h.kind, h.row_id, h.model) for h in hits] == [
        ("workflow", 7771, "sonic-2")
    ]


def test_far_future_dates_are_outside_the_horizon():
    docs = [
        ("workflow", 1, {"tts": {"provider": "openai", "model": "gpt-4o-mini-tts"}})
    ]
    assert (
        find_deprecated_usage(docs, today=dt.date(2026, 10, 6), horizon_days=14) == []
    )


def test_walks_nested_v2_and_realtime_shapes_and_flags_legacy():
    docs = [
        (
            "org",
            5,
            {
                "version": 2,
                "byok": {
                    "pipeline": {
                        "tts": {"provider": "cartesia", "model": "sonic-turbo"}
                    }
                },
            },
        ),
        (
            "workflow",
            9,
            {
                "model_overrides": {
                    "realtime": {
                        "provider": "grok_realtime",
                        "model": "grok-voice-think-fast-1.0",
                    }
                }
            },
        ),
        (
            "workflow_definition",
            4,
            {
                "nodes": [
                    {"data": {"tts": {"provider": "cartesia", "model": "sonic-2"}}}
                ]
            },
        ),
    ]
    hits = find_deprecated_usage(docs, today=dt.date(2026, 10, 6), horizon_days=14)
    assert [(h.row_id, h.path, h.state) for h in hits] == [
        (5, "byok.pipeline.tts", "shutdown"),
        (9, "model_overrides.realtime", "legacy"),
        (4, "nodes[0].data.tts", "shutdown"),
    ]


def test_hit_is_printed_in_b0_28_shape():
    (hit,) = find_deprecated_usage(
        [("workflow", 7771, {"tts": {"provider": "cartesia", "model": "sonic-2"}})],
        today=dt.date(2026, 10, 6),
        horizon_days=14,
    )
    line = format_hit(hit)
    assert line.startswith("deprecated_model_in_use ")
    for field in ("where=workflow#7771:tts", "reason=", "hint=replace with sonic-3.6"):
        assert field in line


def _models(docs):
    return sorted(
        h.model for h in find_deprecated_usage(docs, today=TODAY, horizon_days=14)
    )


def test_dated_cartesia_snapshots_are_found():
    docs = [
        (
            "workflow",
            1,
            {"tts": {"provider": "cartesia", "model": "sonic-2-2025-06-11"}},
        ),
        (
            "workflow",
            2,
            {"tts": {"provider": "cartesia", "model": "sonic-turbo-2025-06-04"}},
        ),
        (
            "workflow",
            3,
            {"tts": {"provider": "cartesia", "model": "sonic-3-2026-01-12"}},
        ),
        (
            "workflow",
            4,
            {"tts": {"provider": "cartesia", "model": "sonic-3.6-2026-08-27"}},
        ),
    ]
    assert _models(docs) == ["sonic-2-2025-06-11", "sonic-turbo-2025-06-04"]


def test_already_sunset_cartesia_models_are_found():
    docs = [
        ("org", i, {"tts": {"provider": "cartesia", "model": m}})
        for i, m in enumerate(
            ["sonic", "sonic-english", "sonic-multilingual", "sonic-2024-12-12"]
        )
    ]
    assert len(_models(docs)) == 4


def test_json_string_payloads_are_decoded_even_when_double_encoded():
    inner = {"tts": {"provider": "cartesia", "model": "sonic-2"}}
    docs = [
        ("workflow", 1, json.dumps(inner)),
        ("workflow", 2, {"model_overrides": json.dumps(inner)}),
        ("workflow", 3, json.dumps(json.dumps(inner))),
        ("workflow", 4, {"note": "{not json", "other": "[1, 2]"}),
    ]
    hits = find_deprecated_usage(docs, today=TODAY, horizon_days=14)
    assert [(h.row_id, h.path) for h in hits] == [
        (1, "tts"),
        (2, "model_overrides.tts"),
        (3, "tts"),
    ]


def test_text_regex_matches_quoted_model_values_only():
    rx = build_text_regex(["sonic-2", "sonic-2-*", "o3*"])
    assert re.search(rx, json.dumps({"tts": {"model": "sonic-2"}}))
    assert re.search(rx, json.dumps({"model": "sonic-2-2025-06-11"}))
    assert re.search(rx, json.dumps(json.dumps({"model": "sonic-2"})))  # double-encoded
    assert not re.search(
        rx, json.dumps({"model": "SONIC-2"})
    )  # case-sensitive, as status_for matches
    assert not re.search(rx, json.dumps({"model": "sonic-20"}))
    assert not re.search(rx, json.dumps({"prompt": "say sonic-2 and sonic-2-x aloud"}))
    assert re.search(rx, json.dumps({"model": "o3-mini"}))
    span = build_text_regex(["gpt-5*-2025-08-07"])
    assert re.search(span, json.dumps({"model": "gpt-5-mini-2025-08-07"}))
    assert not re.search(
        span, json.dumps({"a": "gpt-5-mini", "b": "x-2025-08-07"})
    )  # a glob never spans two strings


def test_text_regex_rejects_unsupported_glob_syntax():
    with pytest.raises(ValueError):
        build_text_regex(["sonic-?"])


def test_blocking_patterns_follow_horizon_and_model_kinds():
    now = blocking_patterns(today=TODAY + dt.timedelta(days=14))
    assert {"sonic-2", "sonic-2-*", "sonic-turbo-*", "sonic-3-2025-10-27"} <= set(now)
    assert (
        "grok-voice-think-fast-1.0" not in now
    )  # legacy never fails the sweep, so no text fallback
    assert not {"o3*", "line-sdk-hosting", "v1/prompts", "eleven_v4"} & set(
        now
    )  # not yet in their window
    later = set(blocking_patterns(today=dt.date(2027, 6, 1)))
    assert "o3*" in later
    assert (
        not {
            "line-sdk-hosting",
            "v1/prompts",
            "evals",
            "voice-sdk",
            "eleven_v4",
            "gemini-tts-promo-pricing",
        }
        & later
    )


def _sweep_regex():
    return build_text_regex(blocking_patterns(today=TODAY + dt.timedelta(days=14)))


def test_row_missed_by_structured_walk_becomes_unstructured_hit():
    docs = [
        ("workflow", 1, {"tts": {"provider": "cartesia", "model": "sonic-2"}}),
        ("workflow", 2, {"model_overrides": {"tts": {"model": "sonic-2"}}}),
    ]
    structured = find_deprecated_usage(docs, today=TODAY, horizon_days=14)
    assert [h.row_id for h in structured] == [1]
    merged = with_unstructured(
        structured, [("workflow", 1), ("workflow", 2), ("org", 2)], docs, _sweep_regex()
    )
    assert [(h.kind, h.row_id, h.state) for h in merged] == [
        ("workflow", 1, "shutdown"),
        ("org", 2, "unstructured"),
        ("workflow", 2, "unstructured"),
    ]
    line = format_hit(merged[2])
    assert (
        line.startswith("unstructured_hit where=workflow#2:")
        and "state=unstructured" in line
    )
    assert "reason=" in line and "hint=" in line


def test_legacy_structured_hit_does_not_hide_provider_less_shutdown_in_same_row():
    doc = {
        "model_overrides": {
            "stt": {"provider": "assemblyai", "model": "u3-rt-pro"},
            "tts": {"model": "sonic-2"},
        }
    }
    docs = [("workflow_definition", 107, doc)]
    structured = find_deprecated_usage(docs, today=TODAY, horizon_days=14)
    assert [h.state for h in structured] == ["legacy"]
    merged = with_unstructured(
        structured, [("workflow_definition", 107)], docs, _sweep_regex()
    )
    assert [h.state for h in merged] == ["legacy", "unstructured"]


def test_lines_carry_state_and_date():
    docs = [
        ("workflow", 1, {"tts": {"provider": "cartesia", "model": "sonic-2"}}),
        (
            "workflow",
            2,
            {
                "realtime": {
                    "provider": "grok_realtime",
                    "model": "grok-voice-think-fast-1.0",
                }
            },
        ),
    ]
    a, b = find_deprecated_usage(docs, today=TODAY, horizon_days=14)
    assert "state=shutdown date=2026-10-20" in format_hit(a)
    assert "state=legacy date=none" in format_hit(b)


def _run_main(monkeypatch, capsys, docs, text_rows=()):
    async def fake_load(url, pattern):
        return list(docs), list(text_rows)

    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused")
    monkeypatch.setattr(sweep, "_load_rows", fake_load)
    code = sweep.main(["--horizon-days", "3650"])
    return code, capsys.readouterr().out


def _run_main_on_tables(monkeypatch, capsys, tables):
    """The whole sweep, its own queries included, on a database of rows by table: {table: [row by column]}."""

    class Connection:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, statement, parameters=None):
            columns, _, rest = str(statement).partition(" FROM ")
            if not rest:
                return []
            table, _, where = rest.partition(" ")
            rows = tables.get(table, [])
            for column, value in re.findall(r"(\w+) <> '(\w+)'", where):
                rows = [row for row in rows if row[column] != value]
            names = [name.strip() for name in columns.split("SELECT")[1].split(",")]
            return [tuple(row[name] for name in names) for row in rows]

    class Engine:
        def connect(self):
            return Connection()

        async def dispose(self):
            pass

    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused")
    monkeypatch.setattr(
        "sqlalchemy.ext.asyncio.create_async_engine", lambda url: Engine()
    )
    code = sweep.main(["--horizon-days", "3650"])
    return code, capsys.readouterr().out


def _catalog_tables(configuration, **providers):
    """The two catalog tables: one configuration, and a connection per provider whose uuid is its keyword."""
    return {
        "model_configurations": [{"id": 9, "configuration": configuration}],
        "provider_connections": [
            {"uuid": uuid, "provider": provider} for uuid, provider in providers.items()
        ],
    }


def _selection(uuid, **settings):
    return {"provider_connection_uuid": uuid, "settings": settings}


def test_a_retired_model_of_the_catalog_fails_the_sweep(monkeypatch, capsys):
    tables = _catalog_tables(
        {"version": 3, "mode": "pipeline", "tts": _selection("c1", model="sonic-2")},
        c1="cartesia",
    )
    code, out = _run_main_on_tables(monkeypatch, capsys, tables)
    assert code == 1 and "where=model_configuration#9:tts state=shutdown" in out


def test_a_catalog_model_is_judged_by_the_service_that_runs_it(monkeypatch, capsys):
    """An account names its provider; the retirements are written by service: the realtime one of an OpenAI account."""
    configuration = {
        "version": 3,
        "mode": "realtime",
        # Azure's model is a deployment name: the id OpenAI retires says nothing here.
        "llm": _selection("c1", model="gpt-4.1-mini"),
        "realtime": _selection("c2", model="gpt-realtime"),
        "llm_fallback": {
            "version": 1,
            "rules": [
                {
                    "condition": {"type": "error"},
                    "target": _selection("c2", model="gpt-4.1"),
                }
            ],
        },
    }
    tables = _catalog_tables(configuration, c1="azure", c2="openai")
    code, out = _run_main_on_tables(monkeypatch, capsys, tables)
    assert code == 1
    assert [line.split()[1] for line in out.splitlines()] == [
        "where=model_configuration#9:realtime",
        "where=model_configuration#9:llm_fallback.rules[0].target",
    ]
    assert "openai_realtime/gpt-realtime retired" in out


def test_a_catalog_service_without_a_model_runs_the_default_of_its_provider():
    from api.services.configuration.registry import OpenAILLMService

    read = sweep._as_read({"llm": _selection("c1", temperature=0.2)}, {"c1": "openai"})
    assert read["llm"] == {
        "provider": "openai",
        "model": OpenAILLMService.model_fields["model"].default,
        "temperature": 0.2,
    }


def test_a_catalog_model_whose_account_is_unknown_is_still_reported(
    monkeypatch, capsys
):
    tables = _catalog_tables({"tts": _selection("gone", model="sonic-2")})
    code, out = _run_main_on_tables(monkeypatch, capsys, tables)
    assert code == 1 and "unstructured_hit where=model_configuration#9:" in out
    # The hint sends the operator to what the sweep reads.
    assert "provider_connections" in out and "model_overrides" not in out


def test_the_retired_places_no_run_reads_are_not_reported(monkeypatch, capsys):
    retired = {"tts": {"provider": "cartesia", "model": "sonic-2"}}
    inline = {
        "model_overrides": retired,
        "model_configuration_v2_override": retired,
        "max_call_duration": 60,
    }
    tables = {
        "workflows": [{"id": 1, "workflow_configurations": inline}],
        "workflow_definitions": [
            {"id": 2, "workflow_configurations": inline, "workflow_json": {}}
        ],
        "organization_configurations": [
            {"id": 3, "key": "MODEL_CONFIGURATION_V2", "value": retired}
        ],
        "user_configurations": [
            {"id": 4, "key": "MODEL_CONFIGURATION", "configuration": retired}
        ],
    }
    assert _run_main_on_tables(monkeypatch, capsys, tables) == (0, "")


def test_a_model_the_definition_still_uses_is_found_next_to_a_retired_key(
    monkeypatch, capsys
):
    configurations = {
        "model_overrides": {"tts": {"provider": "cartesia", "model": "sonic-turbo"}},
        "voicemail_detection": {"provider": "openai", "model": "gpt-4.1-mini"},
        "model_configuration_override": {"tts": _selection("c1", model="sonic-2")},
    }
    tables = {
        **_catalog_tables({}, c1="cartesia"),
        "workflow_definitions": [
            {"id": 2, "workflow_configurations": configurations, "workflow_json": {}}
        ],
    }
    code, out = _run_main_on_tables(monkeypatch, capsys, tables)
    assert code == 1 and "sonic-turbo" not in out
    assert "where=workflow_definition#2:voicemail_detection state=shutdown" in out
    assert (
        "where=workflow_definition#2:model_configuration_override.tts state=shutdown"
        in out
    )


def _run_main_with_sql_regex(monkeypatch, capsys, docs):
    """Like _run_main, but the text rows come from the sweep's own regex, as _load_rows marks them."""

    async def fake_load(url, pattern):
        return list(docs), [
            (k, i) for k, i, doc in docs if sweep._text_hit(pattern, doc)
        ]

    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://unused")
    monkeypatch.setattr(sweep, "_load_rows", fake_load)
    code = sweep.main(["--horizon-days", "3650"])
    return code, capsys.readouterr().out


@pytest.mark.parametrize(
    "doc",
    [
        {
            "llm": {"provider": "azure", "model": "gpt-4.1-mini"}
        },  # openai retires the id, azure has no entry
        {
            "realtime": {
                "provider": "google_vertex_realtime",
                "model": "gemini-2.5-flash-native-audio-preview-12-2025",
            }
        },
    ],
    ids=["active-under-another-provider", "legacy-under-another-provider"],
)
def test_a_row_whose_every_model_id_was_resolved_is_never_unstructured(
    monkeypatch, capsys, doc
):
    code, out = _run_main_with_sql_regex(monkeypatch, capsys, [("workflow", 1, doc)])
    assert "unstructured_hit" not in out and code == 0


def test_a_provider_less_id_next_to_a_resolved_pair_is_still_unstructured(
    monkeypatch, capsys
):
    doc = {
        "llm": {"provider": "azure", "model": "gpt-4.1-mini"},
        "model_overrides": {"tts": {"model": "sonic-2"}},
    }
    code, out = _run_main_with_sql_regex(monkeypatch, capsys, [("workflow", 1, doc)])
    assert code == 1 and "unstructured_hit where=workflow#1:" in out


def test_a_provider_less_id_inside_a_list_next_to_a_resolved_pair_is_still_unstructured(
    monkeypatch, capsys
):
    doc = {
        "llm": {"provider": "azure", "model": "gpt-4.1-mini"},
        "nodes": [{"model_overrides": {"tts": {"model": "sonic-2"}}}],
    }
    code, out = _run_main_with_sql_regex(monkeypatch, capsys, [("workflow", 1, doc)])
    assert code == 1 and "unstructured_hit where=workflow#1:" in out


@pytest.mark.parametrize(
    "doc",
    [
        {
            "tts": {"provider": "cartesia", "model": "sonic-3.6"},
            "nodes": [{"data": {"name": "Aurora"}}],
        },
        {
            "tts": {
                "provider": "elevenlabs",
                "model": "eleven_flash_v2_5",
                "voice": "Blizzard",
            }
        },
        {
            "llm": {"provider": "azure", "model": "gpt-4.1-mini"},
            "nodes": [{"data": {"name": "Aurora"}}],
        },
    ],
    ids=[
        "node-named-Aurora",
        "voice-named-Blizzard",
        "node-named-Aurora-next-to-a-resolved-pair",
    ],
)
def test_a_name_that_differs_from_a_retired_id_only_in_case_is_not_a_hit(
    monkeypatch, capsys, doc
):
    """status_for matches ids case-sensitively, so a persona "Aurora" is not LMNT's retired ``aurora`` here either."""
    code, out = _run_main_with_sql_regex(monkeypatch, capsys, [("workflow", 1, doc)])
    assert out == "" and code == 0


def test_the_walk_looks_inside_a_resolved_pair():
    doc = {
        "tts": {
            "provider": "cartesia",
            "model": "sonic-3.6",
            "fallback": {"provider": "cartesia", "model": "sonic-2"},
        }
    }
    hits = find_deprecated_usage([("workflow", 1, doc)], today=TODAY, horizon_days=14)
    assert [(h.path, h.model, h.state) for h in hits] == [
        ("tts.fallback", "sonic-2", "shutdown")
    ]


def test_exit_code_is_1_for_shutdown(monkeypatch, capsys):
    code, out = _run_main(
        monkeypatch,
        capsys,
        [("workflow", 1, {"tts": {"provider": "cartesia", "model": "sonic-2"}})],
    )
    assert code == 1 and "state=shutdown" in out


def test_saved_lmnt_config_is_a_shutdown_hit(monkeypatch, capsys):
    code, out = _run_main(
        monkeypatch,
        capsys,
        [("workflow", 1, {"tts": {"provider": "lmnt", "model": "aurora"}})],
    )
    assert code == 1 and "where=workflow#1:tts state=shutdown" in out


def test_exit_code_is_0_when_only_legacy(monkeypatch, capsys):
    docs = [
        (
            "workflow",
            1,
            {
                "realtime": {
                    "provider": "grok_realtime",
                    "model": "grok-voice-think-fast-1.0",
                }
            },
        )
    ]
    code, out = _run_main(monkeypatch, capsys, docs)
    assert code == 0 and "state=legacy" in out


def test_legacy_only_row_exits_0_with_the_real_text_regex(monkeypatch, capsys):
    rx = build_text_regex(blocking_patterns(today=TODAY + dt.timedelta(days=14)))
    docs = [
        ("workflow", 1, {"stt": {"provider": "assemblyai", "model": "u3-rt-pro"}}),
        (
            "workflow",
            2,
            {
                "realtime": {
                    "provider": "grok_realtime",
                    "model": "grok-voice-think-fast-1.0",
                }
            },
        ),
    ]
    text_rows = [(k, i) for k, i, doc in docs if sweep._text_hit(rx, doc)]
    code, out = _run_main(monkeypatch, capsys, docs, text_rows=text_rows)
    assert code == 0 and "unstructured_hit" not in out


def test_exit_code_is_1_for_unstructured_only(monkeypatch, capsys):
    code, out = _run_main(
        monkeypatch, capsys, [("workflow", 9, {"x": 1})], text_rows=[("workflow", 9)]
    )
    assert code == 1 and "unstructured_hit" in out


def test_exit_code_is_0_with_no_hits(monkeypatch, capsys):
    code, out = _run_main(
        monkeypatch,
        capsys,
        [("workflow", 1, {"tts": {"provider": "cartesia", "model": "sonic-3.6"}})],
    )
    assert code == 0 and out == ""


def test_utc_today_uses_utc_not_local_time():
    def clock(tz=None):  # 23:30 at UTC-5 is already the next day in UTC
        base = dt.datetime(
            2026, 10, 6, 23, 30, tzinfo=dt.timezone(dt.timedelta(hours=-5))
        )
        return base.astimezone(tz) if tz else base.replace(tzinfo=None)

    assert sweep._utc_today(clock) == dt.date(2026, 10, 7)


def test_sources_cover_draft_definitions_templates_and_user_configs_with_real_columns():
    from api.db.models import Base

    kinds = {s.kind for s in sweep._SOURCES}
    assert {
        "workflow_definition",
        "workflow_definition_json",
        "workflow_template",
        "user_config",
        "org",
        "workflow",
    } <= kinds
    for s in sweep._SOURCES:
        assert s.column in Base.metadata.tables[s.table].c, s
        if s.table == "workflow_definitions":
            assert "'draft'" in s.where and "'published'" in s.where


_DEFINITION_SOURCES = [s for s in sweep._SOURCES if s.table == "workflow_definitions"]


@pytest.mark.parametrize("source", _DEFINITION_SOURCES, ids=lambda s: s.column)
def test_the_versions_a_campaign_pins_are_those_of_the_catalog_backfill(source):
    from api.tests._migration_sql import load_migration

    def squeezed(sql):
        return "".join(sql.split())

    backfill = squeezed(load_migration("b3c1d9e4f7a2")._LEGACY_ROWS_SQL)
    pinned = re.search(
        r"\(SELECTc\.organization_id,.*?ASpins\(definition_id\)\)", backfill
    )
    assert pinned and pinned.group() in squeezed(source.where)


@pytest.mark.parametrize("source", _DEFINITION_SOURCES, ids=lambda s: s.column)
async def test_an_archived_version_is_read_only_if_a_campaign_of_its_organization_pins_it(
    async_session, source
):
    from sqlalchemy import text

    from api.db.models import CampaignModel, WorkflowDefinitionModel
    from api.tests._at_rest_seed import new_context

    context, other = await new_context(async_session), await new_context(async_session)
    workflow = context["workflow"]
    versions = {
        name: WorkflowDefinitionModel(
            workflow_id=workflow.id, workflow_json={}, status=status
        )
        for name, status in {
            "draft": "draft",
            "published": "published",
            "pinned": "archived",
            "pinned-by-another-organization": "archived",
            "not-pinned": "archived",
        }.items()
    }
    async_session.add_all(versions.values())
    await async_session.flush()

    def campaign(organization_id, metadata):
        return CampaignModel(
            name="c",
            organization_id=organization_id,
            workflow_id=workflow.id,
            created_by=context["user"].id,
            source_id="test",
            state="completed",
            orchestrator_metadata=metadata,
        )

    def split(*names):
        ids = [None, *(versions[name].id for name in names)]
        return {
            "traffic_split": {"variants": [{"workflow_definition_id": i} for i in ids]}
        }

    async_session.add_all(
        [
            campaign(workflow.organization_id, split("pinned")),
            campaign(workflow.organization_id, {}),
            campaign(
                other["workflow"].organization_id,
                split("pinned-by-another-organization"),
            ),
        ]
    )
    await async_session.flush()

    found = await async_session.execute(
        text(f"SELECT id FROM {source.table} {source.where}")
    )
    read = set(found.scalars())
    assert {name for name, row in versions.items() if row.id in read} == {
        "draft",
        "published",
        "pinned",
    }


def _retired_at_horizon(provider, model):
    return (
        status_for(provider, model, today=TODAY + dt.timedelta(days=14)).state
        == "shutdown"
    )


@pytest.mark.parametrize("model", ["sonic-2", "Sonic-2", "SONIC-2"])
async def test_the_text_pass_on_stored_rows_marks_a_pair_model_only_where_status_for_retires_it(
    setup_test_database, test_engine, model
):
    """The text match agrees with status_for (case-sensitive), run on a real row by the sweep's own queries."""
    from sqlalchemy import text

    doc = json.dumps({"tts": {"provider": "cartesia", "model": model}})
    async with test_engine.begin() as conn:
        row_id = (
            await conn.execute(
                text(
                    "INSERT INTO workflow_templates (template_name, template_description, template_json) "
                    "VALUES ('deprecation-sweep-case', 'deprecation-sweep-case', CAST(:doc AS json)) RETURNING id"
                ),
                {"doc": doc},
            )
        ).scalar_one()
    try:
        _docs, text_rows = await sweep._load_rows(setup_test_database, _sweep_regex())
    finally:
        async with test_engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM workflow_templates WHERE id = :id"), {"id": row_id}
            )
    assert (("workflow_template", row_id) in text_rows) == _retired_at_horizon(
        "cartesia", model
    )


def test_script_runs_from_repo_root_without_pythonpath():
    env = {
        k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DATABASE_URL")
    }
    r = subprocess.run(
        [sys.executable, "scripts/xpand/deprecation_sweep.py"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 2 and "deprecation_sweep_no_database" in r.stdout, r.stderr


# --- documents encrypted at rest (VOZ-N0-24c) ---------------------------------------------------------------------


def _key(monkeypatch, value):
    from api.services.security import credential_box

    if value is None:
        monkeypatch.delenv(credential_box.ENV, raising=False)
    else:
        monkeypatch.setenv(credential_box.ENV, value)
    credential_box.load_keys.cache_clear()


def _whole_token(monkeypatch, table, row_id, column, document):
    """A document stored whole as one token, as the encryption at rest writes it."""
    import base64

    from api.services.security import credential_box

    key = "k1=" + base64.b64encode(os.urandom(32)).decode()
    _key(monkeypatch, key)
    plaintext = json.dumps(document, separators=(",", ":")).encode()
    token = credential_box.encrypt(
        plaintext, credential_box.aad_for(table, row_id, column, ())
    )
    return key, token


def test_an_encrypted_org_configuration_is_opened_and_swept(monkeypatch, capsys):
    document = {
        "byok": {
            "pipeline": {
                "tts": {"provider": "cartesia", "model": "sonic-2", "api_key": "x" * 20}
            }
        }
    }
    _key_value, token = _whole_token(
        monkeypatch, "organization_configurations", 5, "value", document
    )
    code, out = _run_main(monkeypatch, capsys, [("org", 5, token)])
    assert code == 1
    assert "where=org#5:byok.pipeline.tts state=shutdown" in out


def test_an_encrypted_user_configuration_goes_through_the_text_regex(
    monkeypatch, capsys
):
    _key_value, token = _whole_token(
        monkeypatch,
        "user_configurations",
        8,
        "configuration",
        {"model_overrides": {"tts": "sonic-2"}},
    )
    code, out = _run_main(monkeypatch, capsys, [("user_config", 8, token)])
    assert code == 1 and "unstructured_hit where=user_config#8" in out


@pytest.mark.parametrize("key", [None, "wrong"])
def test_a_token_the_sweep_cannot_open_exits_non_zero(monkeypatch, capsys, key):
    import base64

    _key_value, token = _whole_token(
        monkeypatch,
        "organization_configurations",
        5,
        "value",
        {"tts": {"provider": "cartesia", "model": "sonic-3.6"}},
    )
    _key(
        monkeypatch,
        None if key is None else "k1=" + base64.b64encode(os.urandom(32)).decode(),
    )
    code, out = _run_main(
        monkeypatch, capsys, [("org", 5, token), ("workflow", 1, {"x": 1})]
    )
    assert code == 3
    (line,) = [
        line
        for line in out.splitlines()
        if line.startswith("deprecation_sweep_encrypted_unreadable")
    ]
    assert "where=org#5" in line and "reason=" in line and "hint=" in line
    assert token not in out


def test_a_double_encoded_token_text_is_opened_too(monkeypatch, capsys):
    document = {"tts": {"provider": "cartesia", "model": "sonic-2"}}
    _key_value, token = _whole_token(
        monkeypatch, "organization_configurations", 6, "value", document
    )
    code, out = _run_main(monkeypatch, capsys, [("org", 6, json.dumps(token))])
    assert code == 1 and "where=org#6:tts state=shutdown" in out


@pytest.mark.parametrize("model", ["sonic-2", "Sonic-2", "SONIC-2"])
def test_the_python_text_pass_marks_a_pair_model_only_where_status_for_retires_it(
    monkeypatch, model
):
    _key_value, token = _whole_token(
        monkeypatch,
        "organization_configurations",
        5,
        "value",
        {"tts": {"provider": "cartesia", "model": model}},
    )
    _docs, rows, unreadable = sweep.open_encrypted_rows(
        [("org", 5, token)], [], _sweep_regex()
    )
    assert unreadable == []
    assert (rows == [("org", 5)]) == _retired_at_horizon("cartesia", model)


def _leaf_sealed_workflow(monkeypatch):
    """A workflow configuration whose secret leaf (a ``credentials`` object) is a token, as the app stores it."""
    import base64

    from api.services.security.credential_documents import seal_document

    _key(monkeypatch, "k1=" + base64.b64encode(os.urandom(32)).decode())
    document = {
        "model_configuration_v2_override": {
            "tts": {"credentials": {"provider": "cartesia", "model": "sonic-2"}}
        }
    }
    sealed = seal_document("workflows", 4, "workflow_configurations", document)
    assert sealed["model_configuration_v2_override"]["tts"]["credentials"].startswith(
        "v1:"
    )
    return sealed


def test_a_leaf_token_inside_a_document_is_opened(monkeypatch, capsys):
    code, out = _run_main(
        monkeypatch, capsys, [("workflow", 4, _leaf_sealed_workflow(monkeypatch))]
    )
    assert code == 1
    assert (
        "where=workflow#4:model_configuration_v2_override.tts.credentials state=shutdown"
        in out
    )


def test_a_leaf_token_the_sweep_cannot_open_exits_non_zero(monkeypatch, capsys):
    sealed = _leaf_sealed_workflow(monkeypatch)
    _key(monkeypatch, None)
    code, out = _run_main(monkeypatch, capsys, [("workflow", 4, sealed)])
    assert code == 3
    (line,) = [
        line
        for line in out.splitlines()
        if line.startswith("deprecation_sweep_encrypted_unreadable")
    ]
    assert "where=workflow#4" in line and "reason=" in line and "hint=" in line
