import time

import pytest

from api.services.workflow.tools.custom_tool import render_body_template
from api.services.workflow.workflow_graph import extract_template_variables
from api.utils.template_renderer import render_template


@pytest.mark.parametrize(
    "template",
    [
        "{{a|" + " " * 2_000,
        "{{" * 10_000,
        "{{a|" * 10_000,
        "{{a|b:" * 20_000,
        # Long enough to be slow if the quantifiers give characters back.
        "{{a|x" + " " * 30_000,
        "{{a|b:" + " " * 30_000,
    ],
    ids=[
        "spaces-after-pipe",
        "open-names",
        "open-filters",
        "open-values",
        "spaces-after-filter",
        "spaces-after-colon",
    ],
)
def test_a_long_unclosed_placeholder_does_not_hold_the_renderer(template):
    started = time.perf_counter()
    rendered = render_template(template, {})

    assert time.perf_counter() - started < 0.4
    assert rendered == template


def test_a_filter_of_only_spaces_renders_as_an_empty_filter():
    assert render_template("x{{a|  }}y", {}) == "xy"
    assert render_template("x{{a|  }}y", {"a": "A"}) == "xAy"


@pytest.mark.parametrize(
    "template, rendered",
    [
        ("{{a{{b}}", "{{aB"),
        ("{{a|{{b}}", "{{a|B"),
        ("{{a | fallback:{{b}}}}", "{{a | fallback:B}}"),
    ],
    ids=["in-the-name", "in-the-filter", "in-the-value"],
)
def test_a_placeholder_is_read_from_the_innermost_opening_braces(template, rendered):
    assert render_template(template, {"b": "B"}) == rendered


def test_initial_context_prefix_resolves_against_flat_context():
    context = {
        "first_name": "Abhishek",
        "runtime_configuration": {
            "realtime_model": "gpt-realtime-2",
        },
    }

    assert (
        render_template("Hi {{initial_context.first_name | there}}", context)
        == "Hi Abhishek"
    )
    assert (
        render_template(
            "Model {{initial_context.runtime_configuration.realtime_model}}", context
        )
        == "Model gpt-realtime-2"
    )


def test_initial_context_prefix_prefers_explicit_initial_context():
    context = {
        "first_name": "Flat",
        "initial_context": {
            "first_name": "Nested",
        },
    }

    assert render_template("Hi {{initial_context.first_name}}", context) == "Hi Nested"


def test_initial_context_prefix_uses_fallback_when_missing_from_both_contexts():
    assert (
        render_template("Hi {{initial_context.first_name | there}}", {}) == "Hi there"
    )


def test_clock_variables_are_not_asked_of_source_data():
    """A campaign's contact file cannot supply what the clock supplies.

    ``{{current_time_<TZ>}}`` is resolved here at render time, so a workflow
    using one is complete without a column named after it. Treating it as a
    required variable rejected contact files that had everything they could
    have.
    """
    required = extract_template_variables(
        "Hi {{customer_name}}, it is {{current_time_America/New_York}} "
        "on {{current_weekday_America/New_York}}. {{current_time}} "
        "{{current_weekday}}"
    )

    assert required == {"customer_name"}


def test_clock_variables_still_render():
    rendered = render_template("It is {{current_weekday_America/New_York}}", {})

    assert rendered != "It is "
    assert "{{" not in rendered


def test_a_long_unclosed_body_placeholder_does_not_hold_the_tool():
    template = "{{a|" + " " * 20_000 + "x"

    started = time.perf_counter()
    rendered = render_body_template(template, {})

    assert time.perf_counter() - started < 0.4
    assert rendered == template


@pytest.mark.parametrize(
    "template", ["{{a}}", "{{ a | b }}", "{{a|}}", "{{a | fallback:}}"]
)
def test_a_body_value_that_is_one_placeholder_keeps_its_type(template):
    assert render_body_template(template, {"a": {"n": 1}}) == {"n": 1}
