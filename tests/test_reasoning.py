import json

import httpx
import pytest
from langchain_openai.chat_models.base import BaseChatOpenAI

from langchain_gmi import ChatGMI

# Older langchain-openai releases convert chunks in a module-level function.
STREAMED_REASONING = hasattr(BaseChatOpenAI, "_convert_chunk_to_generation_chunk")


def _reply(request: httpx.Request, field: str | None) -> httpx.Response:
    if not json.loads(request.content).get("stream"):
        message = {"role": "assistant", "content": "323"}
        if field:
            message[field] = "17 * 19"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )
    deltas = [{"role": "assistant", "content": ""}]
    if field:
        deltas += [{field: "17 "}, {field: "* 19"}]
    deltas.append({"content": "323"})
    events = "".join(
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "test-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )
        + "\n\n"
        for delta in deltas
    )
    return httpx.Response(
        200,
        text=events + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


def _model(field: str | None) -> ChatGMI:
    def handle(request: httpx.Request) -> httpx.Response:
        return _reply(request, field)

    return ChatGMI(
        gmi_api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


def _merge(chunks):
    total = chunks[0]
    for chunk in chunks[1:]:
        total += chunk
    return total


async def _invoked(model: ChatGMI):
    return [model.invoke("hi"), await model.ainvoke("hi")]


async def _streamed(model: ChatGMI):
    return [
        _merge(list(model.stream("hi"))),
        _merge([chunk async for chunk in model.astream("hi")]),
    ]


@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_reasoning_is_preserved(field: str) -> None:
    for response in await _invoked(_model(field)):
        assert response.content == "323"
        assert response.additional_kwargs["reasoning_content"] == "17 * 19"


@pytest.mark.skipif(not STREAMED_REASONING, reason="langchain-openai is too old")
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
async def test_streamed_reasoning_is_preserved(field: str) -> None:
    for response in await _streamed(_model(field)):
        assert response.content == "323"
        assert response.additional_kwargs["reasoning_content"] == "17 * 19"
        assert response.response_metadata.get("model_provider") in (None, "gmi-cloud")


async def test_no_reasoning_key_without_reasoning() -> None:
    model = _model(None)
    for response in await _invoked(model) + await _streamed(model):
        assert response.content == "323"
        assert "reasoning_content" not in response.additional_kwargs


async def test_reasoning_appears_in_content_blocks() -> None:
    model = _model("reasoning_content")
    for response in await _invoked(model) + await _streamed(model):
        if not hasattr(response, "content_blocks"):
            pytest.skip("content_blocks requires langchain-core 1.x")
        assert [block["type"] for block in response.content_blocks] == [
            "reasoning",
            "text",
        ]
