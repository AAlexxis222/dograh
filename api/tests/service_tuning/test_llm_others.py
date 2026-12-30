"""``service_tuning`` on the non-OpenAI LLM branches, asserted on the wire.

Google is the one provider whose knobs never reach a chat-completions payload;
its wire equivalent is ``_build_generation_params`` (google/llm.py:364-404),
the dict handed to ``GenerateContentConfig``.
"""

from secrets import token_hex
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from loguru import logger
from openai import NOT_GIVEN

from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)
from api.tests.service_tuning._transport import chat_payload


def test_google_thinking_reaches_generation_params():
    llm = create_llm_service_from_provider(
        provider="google",
        model="gemini-2.5-flash",
        api_key="k",
        tuning={
            "llm": {"google": {"settings": {"thinking": {"thinking_budget": 512}}}}
        },
    )
    params = llm._build_generation_params()
    assert params["thinking_config"]["thinking_budget"] == 512
    assert params["temperature"] == 0.1


def test_sarvam_reasoning_effort_reaches_the_payload():
    llm = create_llm_service_from_provider(
        provider="sarvam",
        model="sarvam-105b",
        api_key="k",
        temperature=0.5,
        tuning={"llm": {"sarvam": {"settings": {"reasoning_effort": "high"}}}},
    )
    assert chat_payload(llm)["reasoning_effort"] == "high"


def test_dograh_llm_gets_temperature_only_when_tuned():
    llm = create_llm_service_from_provider(
        provider="dograh",
        model="default",
        api_key="k",
        tuning={"llm": {"_all": {"settings": {"temperature": 0.2}}}},
    )
    assert chat_payload(llm)["temperature"] == 0.2
    assert (
        chat_payload(
            create_llm_service_from_provider(
                provider="dograh", model="default", api_key="k"
            )
        )["temperature"]
        is NOT_GIVEN
    )


def test_hopper_names_the_shared_knobs_it_drops():
    # Hopper has no row, so ``llm._all`` is the only section that reaches it.
    warnings = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        llm = create_llm_service_from_provider(
            provider="hopper",
            model="gemma-4-31b",
            api_key="k",
            temperature=0.3,
            tuning={"llm": {"_all": {"settings": {"temperature": 0.7}}}},
        )
    finally:
        logger.remove(sink)
    assert chat_payload(llm)["temperature"] == 0.3
    assert [w for w in warnings if w.startswith("service_tuning:")] == [
        "service_tuning: llm._all.settings.temperature dropped for model "
        "gemma-4-31b: Hopper takes no tuning"
    ]


def test_scope_extraction_opts_the_extraction_llm_in():
    llm = create_llm_service(
        SimpleNamespace(
            llm=SimpleNamespace(
                provider="openai", model="gpt-4.1", api_key="k", base_url=None
            )
        ),
        tuning={
            "llm": {"_all": {"settings": {"temperature": 0.9}}},
            "scope": {"extraction": True},
        },
        role="extraction",
    )
    assert chat_payload(llm)["temperature"] == 0.9


def test_llm_tuning_does_not_apply_to_extraction_role_by_default():
    llm = create_llm_service(
        SimpleNamespace(
            llm=SimpleNamespace(
                provider="openai", model="gpt-4.1", api_key="k", base_url=None
            )
        ),
        tuning={"llm": {"_all": {"settings": {"temperature": 0.9}}}},
        role="extraction",
    )
    assert chat_payload(llm)["temperature"] == 0.1


# The gpt-5 chat/completions rule is keyed to the model, so it holds on every
# OpenAI-compatible wire that can carry an OpenAI model, not only on the
# ``openai`` branch (#12).
@pytest.mark.parametrize(
    "provider, model",
    [("dograh", "gpt-5-mini"), ("openrouter", "openai/gpt-5-mini")],
)
def test_gpt5_temperature_fails_by_name_on_every_openai_compatible_wire(
    provider, model
):
    with pytest.raises(HTTPException) as info:
        create_llm_service_from_provider(
            provider=provider,
            model=model,
            api_key="k",
            tuning={"llm": {"_all": {"settings": {"temperature": 0.3}}}},
        )
    assert info.value.status_code == 400 and model in info.value.detail


@pytest.mark.parametrize(
    "provider, model",
    [("dograh", "gpt-5-mini"), ("openrouter", "openai/gpt-5-mini")],
)
def test_gpt5_max_tokens_is_translated_on_every_openai_compatible_wire(provider, model):
    p = chat_payload(
        create_llm_service_from_provider(
            provider=provider,
            model=model,
            api_key="k",
            tuning={"llm": {"_all": {"settings": {"max_tokens": 400}}}},
        )
    )
    assert p["max_completion_tokens"] == 400 and p["max_tokens"] is NOT_GIVEN


def _tuned_payload(provider, model, **settings):
    llm = create_llm_service_from_provider(
        provider=provider,
        model=model,
        api_key=token_hex(8),
        endpoint="https://example.openai.azure.com",
        tuning={"llm": {provider: {"settings": settings}}},
    )
    return chat_payload(llm)


@pytest.mark.parametrize(
    "provider, model",
    [
        ("openai", "o1"),
        ("openai", "o3-mini"),
        ("openai", "o4-mini-2025-04-16"),
        ("atlascloud", "openai/o3"),
        ("openrouter", "openai/o4-mini"),
        ("azure", "o3"),
        ("dograh", "o1-mini"),
        # A fine-tune, a deployment named after the model and a variant.
        ("openai", "ft:o4-mini-2025-04-16:org::id"),
        ("azure", "prod-o3-mini"),
        ("azure", "prod-o3"),
        ("openrouter", "openai/o3:online"),
    ],
)
def test_an_o_series_model_takes_the_cap_as_max_completion_tokens(provider, model):
    uncapped = _tuned_payload(provider, model, top_p=0.5, seed=7)
    assert uncapped["max_completion_tokens"] is NOT_GIVEN
    # The cap is all that changes in the request.
    assert _tuned_payload(provider, model, top_p=0.5, seed=7, max_tokens=400) == {
        **uncapped,
        "max_completion_tokens": 400,
    }
    both = _tuned_payload(provider, model, max_tokens=400, max_completion_tokens=900)
    assert (both["max_tokens"], both["max_completion_tokens"]) == (NOT_GIVEN, 900)


@pytest.mark.parametrize(
    "model",
    [
        *("gpt-4o", "gpt-4o-mini", "chatgpt-4o-latest", "ft:gpt-4o-mini:org::id"),
        *("gpt-oss-120b", "o2-mini", "o30", "foo1-x", "foo3-mini", "grok-3-mini"),
    ],
)
def test_any_other_unlisted_model_keeps_the_cap_as_max_tokens(model):
    payload = _tuned_payload("openai", model, max_tokens=400)
    assert payload["max_tokens"] == 400
    assert payload["max_completion_tokens"] is NOT_GIVEN


# Untuned, the openrouter and azure branches hardcode ``temperature: 0.1`` in
# the base kwargs, which the gpt-5 rule (a plan rewrite) never saw, so an
# untuned gpt-5 workflow on those wires sent a temperature the model rejects.
@pytest.mark.parametrize(
    "provider, model, kwargs",
    [
        ("openrouter", "openai/gpt-5-mini", {}),
        ("azure", "gpt-5", {"endpoint": "https://example.openai.azure.com"}),
    ],
)
def test_untuned_gpt5_on_openrouter_and_azure_sends_no_temperature(
    provider, model, kwargs
):
    llm = create_llm_service_from_provider(
        provider=provider, model=model, api_key="k", **kwargs
    )
    assert chat_payload(llm)["temperature"] is NOT_GIVEN


@pytest.mark.parametrize(
    "provider, kwargs",
    [("openrouter", {}), ("azure", {"endpoint": "https://example.openai.azure.com"})],
)
def test_control_untuned_gpt41_on_openrouter_and_azure_keeps_temperature(
    provider, kwargs
):
    llm = create_llm_service_from_provider(
        provider=provider, model="gpt-4.1", api_key="k", **kwargs
    )
    assert chat_payload(llm)["temperature"] == 0.1
