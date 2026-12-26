"""A connection URL that carries user info is refused whether or not its scheme is written.

The clients read a URL without a scheme as https, so its user info is a credential like any other."""

from uuid import uuid4

import pytest

from api.services.configuration import check_validity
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


FORMS = {
    "scheme": "https://{}proxy.example/v1",
    "websocket": "wss://{}proxy.example/v1",
    "no-scheme": "{}proxy.example/v1",
    "port": "{}proxy.example:8443",
    "slashes": "//{}proxy.example/v1",
    "slashes-after-scheme": "https:////{}proxy.example/v1",
    "backslashes-after-scheme": r"https:\\{}proxy.example/v1",
    "scheme-in-path": "{}proxy.example/x://y",
    "two-schemes": "https://https://{}proxy.example/v1",
    "two-schemes-without-slashes-between": "https:https://{}proxy.example/v1",
    "slashes-before-the-scheme": "//https://{}proxy.example/v1",
    "at-in-path": "https://{}proxy.example/v1/@x",
}
USER_INFO = {
    "both": lambda: f"{uuid4().hex}:{uuid4().hex}@",
    "empty-user": lambda: f":{uuid4().hex}@",
    "empty-password": lambda: f"{uuid4().hex}:@",
    "user-only": lambda: f"{uuid4().hex}@",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("user_info", USER_INFO.values(), ids=USER_INFO)
@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)
async def test_user_info_is_refused_in_every_form(api, monkeypatch, form, user_info):
    response = await _post(api, monkeypatch, form.format(user_info()))
    assert response.status_code == 422
    api.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)
async def test_every_form_is_accepted_without_user_info(api, monkeypatch, form):
    response = await _post(api, monkeypatch, form.format(""))
    assert response.status_code == 201, response.text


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
