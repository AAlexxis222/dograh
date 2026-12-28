"""A connection URL is a plain address: a scheme, a host, a port and a path. Anything else may carry a credential.

The clients read a URL without a scheme as https, so its user info is a credential like any other."""

from uuid import uuid4

import pytest

from api.services.configuration import check_validity
from api.services.configuration import model_connections as service
from api.services.configuration.options import DEEPGRAM_BASE_URLS
from api.services.configuration.registry import REGISTRY
from api.tests.test_provider_connection_validation import api as api_fixture
from api.utils import url_security

api = api_fixture

PATH = "/model-connections/provider-connections"


def _with_user_info(host, scheme=""):
    return f"{scheme}{uuid4().hex}:{uuid4().hex}@{host}/v1"


async def _post(api, monkeypatch, url, mode="oss"):
    monkeypatch.setattr(url_security, "DEPLOYMENT_MODE", mode)
    monkeypatch.setattr(
        check_validity.UserConfigurationValidator,
        "_check_deepgram_api_key",
        lambda *args, **kwargs: True,
    )
    return await api.client.post(
        PATH,
        json={
            "name": "c",
            "provider": "deepgram",
            "credentials": {"api_key": uuid4().hex},
            "connection_settings": {"base_url": url},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scheme",
    ["https://", "", "//", "///", " //"],
    ids=["scheme", "no-scheme", "two-slashes", "three-slashes", "space-and-slashes"],
)
async def test_user_info_is_refused_with_or_without_a_scheme(api, monkeypatch, scheme):
    url = _with_user_info("proxy.example", scheme)
    response = await _post(api, monkeypatch, url)
    assert response.status_code == 422
    api.create.assert_not_awaited()


PLAIN_FORMS = {
    "scheme": "https://{}proxy.example/v1",
    "websocket": "wss://{}proxy.example/v1",
    "no-scheme": "{}proxy.example/v1",
    "port": "{}proxy.example:8443",
    "scheme-in-path": "{}proxy.example/x://y",
    "at-in-path": "https://{}proxy.example/v1/@x",
}
ODD_FORMS = {
    "slashes": "//{}proxy.example/v1",
    "slashes-after-scheme": "https:////{}proxy.example/v1",
    "backslashes-after-scheme": r"https:\\{}proxy.example/v1",
    "two-schemes": "https://https://{}proxy.example/v1",
    "two-schemes-without-slashes-between": "https:https://{}proxy.example/v1",
    "slashes-before-the-scheme": "//https://{}proxy.example/v1",
    "semicolon-in-the-scheme": "https;//{}proxy.example/v1",
    "space-after-the-scheme": "https ://{}proxy.example/v1",
    "space-after-the-colon": "https: //{}proxy.example/v1",
    "digit-before-the-scheme": "1https://{}proxy.example/v1",
    "unknown-scheme": "h_t://{}proxy.example/v1",
    "double-quote": '"https://{}proxy.example/v1',
    "single-quote": "'https://{}proxy.example/v1",
    "angle-bracket": "<https://{}proxy.example/v1",
    "byte-order-mark": chr(0xFEFF) + "https://{}proxy.example/v1",
    "zero-width-space": chr(0x200B) + "https://{}proxy.example/v1",
}
# Without user info this one reads as a host named "https" and a path.
FORMS = {
    **PLAIN_FORMS,
    **ODD_FORMS,
    "no-colon-in-the-scheme": "https//{}proxy.example/v1",
}
USER_INFO = {
    "both": lambda: f"{uuid4().hex}:{uuid4().hex}@",
    "empty-user": lambda: f":{uuid4().hex}@",
    "empty-password": lambda: f"{uuid4().hex}:@",
    "user-only": lambda: f"{uuid4().hex}@",
    "backslash-in-the-user": lambda: f"domain\\{uuid4().hex}:{uuid4().hex}@",
    "backslash-in-the-password": lambda: f"{uuid4().hex}:{uuid4().hex}\\x@",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("user_info", USER_INFO.values(), ids=USER_INFO)
@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)
async def test_user_info_is_refused_in_every_form(api, monkeypatch, form, user_info):
    response = await _post(api, monkeypatch, form.format(user_info()))
    assert response.status_code == 422
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("form", PLAIN_FORMS.values(), ids=PLAIN_FORMS)
async def test_a_plain_form_is_accepted_without_user_info(api, monkeypatch, form):
    response = await _post(api, monkeypatch, form.format(""))
    assert response.status_code == 201, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ODD_FORMS.values(), ids=ODD_FORMS)
async def test_an_odd_form_is_refused_without_user_info_too(api, monkeypatch, form):
    response = await _post(api, monkeypatch, form.format(""))
    assert response.status_code == 422
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example/v1?x=1",
        "https://proxy.example/v1#x",
        "https://proxy.example/a b",
        "https://proxy.example:port/v1",
        "http://[::1",
        "https://[.]/v1",
        "[.]/v1",
        ["https://proxy.example/v1"],
    ],
    ids=str,
)
async def test_what_is_not_a_plain_address_is_refused(api, monkeypatch, url):
    response = await _post(api, monkeypatch, url)
    assert response.status_code == 422
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url", ["http://[::1", "//proxy.example/v1"], ids=["unreadable", "odd-form"]
)
async def test_the_refusal_says_what_is_accepted_and_not_the_url(api, monkeypatch, url):
    response = await _post(api, monkeypatch, url)
    detail = response.json()["detail"]
    assert "Invalid base_url connection setting" in detail
    assert "a host, an optional port and a path" in detail
    assert "without credentials, a query or a fragment" in detail
    assert url not in detail


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:11434/v1",
        "http://[::1]:8000/v1",
        "HTTPS://PROXY.EXAMPLE/v1/",
        "https://my_host.internal/v1",
        "https://api.cloudflare.com/client/v4/accounts/x/ai/run/@cf/meta/llama",
        " https://proxy.example/v1 ",
        " ",
    ],
)
async def test_an_ordinary_address_or_a_blank_one_is_accepted(api, monkeypatch, url):
    response = await _post(api, monkeypatch, url)
    assert response.status_code == 201, response.text


def test_every_address_the_registry_offers_is_accepted(monkeypatch):
    monkeypatch.setattr(url_security, "DEPLOYMENT_MODE", "oss")
    offered = {
        schema.model_fields[field].default
        for mapping in REGISTRY.values()
        for schema in mapping.values()
        for field in ("base_url", "endpoint")
        if field in schema.model_fields
    }
    urls = {url for url in offered if isinstance(url, str)} | set(DEEPGRAM_BASE_URLS)
    assert "https://api.openai.com/v1" in urls
    for url in urls:
        service._validate_connection_urls({"base_url": url})


@pytest.mark.asyncio
async def test_what_the_url_parser_reads_as_user_info_is_refused(api, monkeypatch):
    """The parser skips a leading control character, so it finds user info behind one."""
    response = await _post(
        api, monkeypatch, chr(0) + _with_user_info("proxy.example", "//")
    )
    assert response.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("url", ["proxy.example/v1", "proxy.example:8443", "[::1]:80"])
async def test_a_bare_host_is_accepted_and_stored_as_typed(api, monkeypatch, url):
    response = await _post(api, monkeypatch, url)
    assert response.status_code == 201, response.text
    assert api.create.call_args.kwargs["connection_settings"] == {"base_url": url}


@pytest.mark.asyncio
async def test_a_bare_host_is_still_refused_in_a_hosted_deployment(api, monkeypatch):
    response = await _post(api, monkeypatch, "proxy.example/v1", mode="saas")
    assert response.status_code == 422
