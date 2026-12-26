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
