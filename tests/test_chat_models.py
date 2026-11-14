import json
from typing import Any

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from openai import RateLimitError
from pydantic import BaseModel, ValidationError

from langchain_gmi import ChatGMI

KEY = "test-gmi-secret"


def completion(content: Any = "hello", **extra: Any) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    message.update(extra.pop("message", {}))
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-ai/DeepSeek-V3.2",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        **extra,
    }


def mock_model(payload: dict[str, Any], requests: list[httpx.Request]) -> ChatGMI:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=payload)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return ChatGMI(gmi_api_key=KEY, http_client=client, max_retries=0)


def test_sync_invoke_posts_openai_wire_request() -> None:
    seen: list[httpx.Request] = []
    model = mock_model(completion("wire reply"), seen)
    result = model.invoke("hi")
    assert result.content == "wire reply"
    assert seen[0].url.path == "/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(seen[0].content)["model"] == "deepseek-ai/DeepSeek-V3.2"
    assert json.loads(seen[0].content)["messages"] == [
        {"content": "hi", "role": "user"}
    ]


@pytest.mark.asyncio
async def test_async_ainvoke_uses_async_http_client() -> None:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion("async reply"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    model = ChatGMI(gmi_api_key=KEY, http_async_client=client, max_retries=0)
    assert (await model.ainvoke("hi")).content == "async reply"
    assert seen[0].url.path.endswith("/chat/completions")
    await client.aclose()


def _sse(*chunks: dict[str, Any]) -> str:
    return (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_text_stream_and_usage(asynchronous: bool) -> None:
    chunks = [
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "raw-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hello"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "raw-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": " world"},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "raw-model",
            "choices": [],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["model"] == "raw-model"
        assert payload["stream_options"] == {"include_usage": True}
        return httpx.Response(
            200,
            text=_sse(*chunks),
            headers={"content-type": "text/event-stream"},
        )

    options = {"stream_options": {"include_usage": True}}
    if asynchronous:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model = ChatGMI(api_key=KEY, model="raw-model", http_async_client=client)
            result = [chunk async for chunk in model.astream("hi", **options)]
    else:
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            model = ChatGMI(api_key=KEY, model="raw-model", http_client=client)
            result = list(model.stream("hi", **options))
    assert "".join(str(chunk.content) for chunk in result) == "Hello world"
    usages = [chunk.usage_metadata for chunk in result if chunk.usage_metadata]
    assert len(usages) == 1
    assert usages[0]["input_tokens"] == 3
    assert usages[0]["output_tokens"] == 2
    assert usages[0]["total_tokens"] == 5


def test_sync_stream_assembles_tool_argument_fragments() -> None:
    seen: list[httpx.Request] = []
    chunks = [
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"q":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"abc"}'}}
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "x",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
        },
    ]

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, text=_sse(*chunks), headers={"content-type": "text/event-stream"}
        )

    model = ChatGMI(
        gmi_api_key=KEY,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        max_retries=0,
    )
    result = list(model.stream("find"))
    assert result
    message = result[0]
    for chunk in result[1:]:
        message += chunk
    assert message.tool_calls == [
        {"name": "lookup", "args": {"q": "abc"}, "id": "call_1", "type": "tool_call"}
    ]
    assert json.loads(seen[0].content)["stream"] is True


@pytest.mark.asyncio
async def test_async_stream_sse() -> None:
    chunks = [
        {
            "id": "s",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "x",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": None,
                }
            ],
        },
    ]
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200, text=_sse(*chunks), headers={"content-type": "text/event-stream"}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    model = ChatGMI(gmi_api_key=KEY, http_async_client=client, max_retries=0)
    result = [chunk async for chunk in model.astream("hi")]
    assert "".join(str(chunk.content) for chunk in result) == "ok"
    assert json.loads(seen[0].content)["stream"] is True
    await client.aclose()


def test_bind_tools_sends_tools_and_parses_tool_response() -> None:
    seen: list[httpx.Request] = []
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": '{"q":"abc"}'},
    }
    model = mock_model(completion(None, message={"tool_calls": [tool_call]}), seen)

    class Lookup(BaseModel):
        q: str

    result = model.bind_tools([Lookup]).invoke("find")
    request = json.loads(seen[0].content)
    assert request["tools"][0]["function"]["name"] == "Lookup"
    assert result.tool_calls[0]["args"] == {"q": "abc"}


class Answer(BaseModel):
    answer: str


def test_structured_output_and_invalid_payload() -> None:
    seen: list[httpx.Request] = []
    model = mock_model(completion('{"answer":"42"}'), seen)
    assert (
        model.with_structured_output(Answer, method="json_schema")
        .invoke("answer")
        .answer
        == "42"
    )
    assert json.loads(seen[0].content)["response_format"]["type"] == "json_schema"

    bad = mock_model(completion('{"answer":42}'), [])
    with pytest.raises(ValidationError):
        bad.with_structured_output(Answer, method="json_schema").invoke("answer")


def test_structured_output_function_calling() -> None:
    seen: list[httpx.Request] = []
    payload = completion(
        None,
        message={
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Answer", "arguments": '{"answer":"42"}'},
                }
            ]
        },
    )
    result = mock_model(payload, seen).with_structured_output(Answer).invoke("answer")
    assert result.answer == "42"
    assert json.loads(seen[0].content)["tools"][0]["function"]["name"] == "Answer"


def test_structured_output_include_raw_preserves_parse_error() -> None:
    malformed = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1,
        "model": "x",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "Answer",
                                "arguments": '{"other":"x"}',
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    model = mock_model(malformed, [])
    result = model.with_structured_output(
        Answer, method="function_calling", include_raw=True
    ).invoke("answer")
    assert isinstance(result["raw"], AIMessage)
    assert result["parsed"] is None
    assert result["parsing_error"] is not None


def test_http_error_propagates_without_retry() -> None:
    calls = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    model = ChatGMI(
        gmi_api_key=KEY,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        max_retries=0,
    )
    with pytest.raises(RateLimitError, match="slow down"):
        model.invoke("hi")
    assert calls == 1


def test_provider_callback_metadata_and_secret_redaction() -> None:
    model = ChatGMI(gmi_api_key=KEY, metadata={"team": "test"})
    assert model.metadata["team"] == "test"
    assert model.metadata["provider"] == "gmi-cloud"
    assert model._get_ls_params()["ls_provider"] == "gmi-cloud"
    assert KEY not in repr(model)
    assert KEY not in model.model_dump_json()

    class MetadataRecorder(BaseCallbackHandler):
        metadata: dict[str, Any] = {}

        def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
            self.metadata = kwargs["metadata"]

    recorder = MetadataRecorder()
    seen: list[httpx.Request] = []
    mock_model(completion(), seen).invoke("hi", config={"callbacks": [recorder]})
    assert recorder.metadata["provider"] == "gmi-cloud"


@pytest.mark.parametrize("name", ["GMI_API_KEY"])
def test_env_api_key(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, KEY)
    assert ChatGMI().gmi_api_key.get_secret_value() == KEY


@pytest.mark.parametrize("value", [None, "", "   ", "key with space"])
def test_missing_or_invalid_key_never_falls_back(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    with pytest.raises(ValueError):
        ChatGMI(gmi_api_key=value)


def test_openai_base_environment_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    assert ChatGMI(gmi_api_key=KEY).root_client.base_url.host == "api.gmi-serving.com"


@pytest.mark.parametrize("arg_name", ["api_key", "openai_api_key"])
def test_explicit_key_aliases_and_secretstr(arg_name: str) -> None:
    from pydantic import SecretStr

    model = ChatGMI(**{arg_name: SecretStr(KEY)})
    assert model.gmi_api_key.get_secret_value() == KEY
