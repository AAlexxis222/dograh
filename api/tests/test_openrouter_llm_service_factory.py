from types import SimpleNamespace
from unittest.mock import patch

import pytest

from api.services.configuration.registry import OpenRouterLLMConfiguration
from api.services.pipecat.service_factory import create_llm_service
from api.tests.service_tuning._transport import chat_payload


def _create_openrouter(**llm):
    config = OpenRouterLLMConfiguration(api_key="test-key", **llm)
    with patch(
        "api.services.pipecat.service_factory.OpenRouterLLMService"
    ) as mock_service:
        create_llm_service(SimpleNamespace(llm=config))
    return mock_service.call_args.kwargs


def _sent_extra_body(provider_order, settings=None):
    """The part of the request that is OpenRouter's own, None when there is none."""
    config = OpenRouterLLMConfiguration(
        api_key="test-key", provider_order=provider_order
    )
    tuning = settings and {"llm": {"openrouter": {"settings": settings}}}
    llm = create_llm_service(SimpleNamespace(llm=config), tuning=tuning)
    return chat_payload(llm).get("extra_body")


ORDER = ["provider-a", "provider-b"]


def test_openrouter_llm_sends_provider_order_in_request_body():
    assert _sent_extra_body(ORDER) == {"provider": {"order": ORDER}}


@pytest.mark.parametrize(
    "order,tuned,sent",
    [
        (ORDER, {"zdr": True}, {"order": ORDER, "zdr": True}),
        ([], {"zdr": True}, {"zdr": True}),
        # A tuned key wins over the configured one.
        (
            ORDER,
            {"order": ["provider-c"], "zdr": True},
            {"order": ["provider-c"], "zdr": True},
        ),
        # A null inside unsets that value; one in place of the object does not
        # erase the configured order.
        (ORDER, {"order": None, "zdr": True}, {"zdr": True}),
        (ORDER, None, {"order": ORDER}),
    ],
)
def test_openrouter_llm_merges_the_tuned_provider_with_the_configured_order(
    order, tuned, sent
):
    assert _sent_extra_body(order, {"provider": tuned}) == {"provider": sent}


def test_openrouter_llm_null_provider_without_an_order_sends_none():
    assert _sent_extra_body([], {"provider": None}) is None


def test_openrouter_llm_without_provider_order_keeps_default_routing():
    kwargs = _create_openrouter()

    assert kwargs["settings"].extra == {}
    assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
