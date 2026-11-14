"""Exercise model discovery at the HTTP boundary."""

import httpx
import pytest
from pydantic import SecretStr

from langchain_gmi import list_gmi_models


def test_models_request_preserves_metadata_and_client(monkeypatch):
    monkeypatch.setenv("GMI_API_KEY", "test-environment-key")

    def handler(request):
        assert request.method == "GET"
        assert str(request.url) == "https://api.gmi-serving.com/v1/models"
        assert request.headers["authorization"] == "Bearer test-environment-key"
        assert request.extensions["timeout"]["read"] == 30.0
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "custom/model", "owned_by": "gmi", "context_length": 8192},
                    {"id": "new/model", "capabilities": ["tools"]},
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        models = list_gmi_models(client=client)
        assert not client.is_closed
    assert models == [
        {"id": "custom/model", "owned_by": "gmi", "context_length": 8192},
        {"id": "new/model", "capabilities": ["tools"], "context_length": None},
    ]


def test_custom_url_key_timeout():
    def handler(request):
        assert str(request.url) == "https://inference.example/v1/models"
        assert request.headers["authorization"] == "Bearer test-explicit-key"
        assert request.extensions["timeout"]["read"] == 5.0
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert (
            list_gmi_models(
                SecretStr("test-explicit-key"),
                base_url="https://inference.example/v1/",
                timeout=5.0,
                client=client,
            )
            == []
        )


@pytest.mark.parametrize(
    "field",
    [
        "context_length",
        "max_model_len",
        "max_context_length",
        "context_window",
    ],
)
def test_context_length_variants(field):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"data": [{"id": "raw-model", field: 4096}]},
            )
        )
    ) as client:
        assert list_gmi_models("test-key", client=client)[0]["context_length"] == 4096


@pytest.mark.parametrize("value", [None, 0, -1, True, "unknown", "4096", 10.5])
def test_invalid_context_length_is_unknown(value):
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"data": [{"id": "raw-model", "context_length": value}]},
            )
        )
    ) as client:
        assert list_gmi_models("test-key", client=client)[0]["context_length"] is None


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"data": None},
        {"data": {}},
        {"data": ["model"]},
        {"data": [{}]},
        {"data": [{"id": ""}]},
        {"data": [{"id": 5}]},
    ],
)
def test_malformed_models_raise(payload):
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=payload),
            )
        ) as client,
        pytest.raises(ValueError),
    ):
        list_gmi_models("test-key", client=client)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_http_errors_propagate(status):
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(status, json={"error": "failure"}),
            )
        ) as client,
        pytest.raises(httpx.HTTPStatusError) as error,
    ):
        list_gmi_models("test-key", client=client)
    assert error.value.response.status_code == status


def test_timeout_propagates():
    def handler(request):
        raise httpx.ReadTimeout("test timeout", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(httpx.ReadTimeout):
            list_gmi_models("test-key", client=client)


def test_invalid_json_propagates():
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content="not JSON"),
            )
        ) as client,
        pytest.raises(ValueError),
    ):
        list_gmi_models("test-key", client=client)


def test_missing_key_never_falls_back_to_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-unrelated-key")
    with pytest.raises(ValueError, match="GMI_API_KEY"):
        list_gmi_models()


def test_owned_client_is_closed(monkeypatch):
    real_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": []}),
        )
    )
    monkeypatch.setattr("langchain_gmi.utils.httpx.Client", lambda: real_client)
    assert list_gmi_models("test-key") == []
    assert real_client.is_closed


@pytest.mark.parametrize("options", [{"base_url": ""}, {"timeout": 0}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        list_gmi_models("test-key", **options)
