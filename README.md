# langchain-gmi

[![GMI Cloud](https://img.shields.io/badge/GMI%20Cloud-Inference-5B5BD6)](https://www.gmicloud.ai/en/developers) [![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

**LangChain integration for GMI Cloud's OpenAI-compatible Inference Engine. Access DeepSeek V4.1 Flash, DeepSeek V3.2, Claude Sonnet 4.5, Qwen3-VL, and leading open-weights models through one unified endpoint, powered by GMI Cloud's ultra-low latency NVIDIA H100 GPU clusters.**

## Install

```bash
pip install langchain-gmi
```

The expanded aliases in this README are on the repository's `main` branch and will be included in the next PyPI release. To use them before that release:

```bash
pip install "git+https://github.com/dhruvil-codes/langchain-gmi.git@main"
```

Set an API key in your environment:

```bash
export GMI_API_KEY="your-gmi-api-key"
```

PowerShell:

```powershell
$env:GMI_API_KEY = "your-gmi-api-key"
```

Requires Python 3.10 or newer. The default endpoint is `https://api.gmi-serving.com/v1`. The integration accepts `gmi_api_key`, `api_key`, or `openai_api_key`; `GMI_API_KEY` is the environment variable fallback. Explicit credentials take precedence. Missing or empty credentials raise `ValueError` during construction. `OPENAI_API_KEY` and OpenAI endpoint environment variables are not used to configure this provider.

```python
llm = ChatGMI(
    model="deepseek-v4.1-flash",
    # gmi_api_key=secret_from_your_secret_manager,
    base_url="https://api.gmi-serving.com/v1",
    timeout=60,
    max_retries=2,
    metadata={"application": "support"},
)
```

Runs include `provider="gmi-cloud"` metadata and `ls_provider="gmi-cloud"` for tracing. API keys use Pydantic secret fields and are excluded from provider-specific exports.

## Quickstart

```python
from langchain_gmi import ChatGMI

llm = ChatGMI(model="deepseek-v4.1-flash")
response = llm.invoke("What makes GMI Cloud H100 clusters fast?")
print(response.content)
```

`ChatGMI` inherits LangChain's chat model methods, including `invoke`/`ainvoke`, `stream`/`astream`, `bind_tools`, and `with_structured_output`. Availability and behavior of model capabilities depend on the selected model and the API's current support.

## Async and streaming

```python
import asyncio

from langchain_gmi import ChatGMI


async def main() -> None:
    llm = ChatGMI(model="deepseek-v4.1-flash")

    response = await llm.ainvoke("Give me a one-sentence summary of inference APIs.")
    print(response.content)

    async for chunk in llm.astream("Count from one to three."):
        print(chunk.content, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
```

For synchronous streaming:

```python
for chunk in llm.stream("Count from one to three."):
    print(chunk.content, end="", flush=True)
```

If your selected model supports usage reporting, pass `stream_options={"include_usage": True}` to `stream` or `astream` and inspect the final chunk's `usage_metadata`. Streaming usage requests are opt-in for this endpoint. Recent `langchain-openai` versions also accept `stream_usage=True`.

## Reasoning output

When a model returns reasoning separately from its answer, `ChatGMI` keeps it in `additional_kwargs`. Streamed chunks carry it piece by piece and combine with `+`; this requires `langchain-openai` 0.3.5 or newer.

```python
response = llm.invoke("What is 17 * 19?")
print(response.additional_kwargs.get("reasoning_content"))
print(response.content)
```

The key is absent when the model returns no reasoning. On recent `langchain-core` versions it also appears as a `reasoning` block in `response.content_blocks`.

## Tool calling

Bind LangChain tools to the model, then invoke it with a message. The model may return tool calls in `AIMessage.tool_calls`; your application is responsible for executing them and returning the results.

```python
from langchain_core.tools import tool

from langchain_gmi import ChatGMI


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


llm = ChatGMI(model="deepseek-v4.1-flash").bind_tools([multiply])
message = llm.invoke("What is 6 times 7?")
print(message.tool_calls)
```

See [`examples/02_agent_with_tools.py`](https://github.com/dhruvil-codes/langchain-gmi/blob/main/examples/02_agent_with_tools.py) for a bounded tool loop with calculator and web search tools.

## Structured output

Use a Pydantic model to validate extracted fields:

```python
from pydantic import BaseModel, Field

from langchain_gmi import ChatGMI


class SupportTicket(BaseModel):
    """Fields extracted from a short support request."""

    category: str = Field(description="Short issue category")
    urgency: int = Field(ge=1, le=5, description="Urgency from 1 (low) to 5 (high)")
    summary: str


extract = ChatGMI(model="deepseek-v4.1-flash").with_structured_output(SupportTicket)
ticket = extract.invoke("My account is locked and our team is blocked from a deadline.")
print(ticket)
```

The integration's default structured-output strategy is `function_calling`. See [`examples/03_structured_output.py`](https://github.com/dhruvil-codes/langchain-gmi/blob/main/examples/03_structured_output.py).

## Models and discovery

The short names below expand to full GMI model IDs, without an added `gmi/` prefix. You can also pass any raw model ID from [GMI Cloud's live catalog](https://console.gmicloud.ai/); unrecognized strings pass through unchanged, including IDs with a legacy `gmi/` prefix. `ChatGMI()` without a model still defaults to `deepseek-v3.2`; the examples explicitly select `deepseek-v4.1-flash`.

Capability columns describe expected model capabilities, rather than results from testing every deployment. Streaming and tool calling were verified live with DeepSeek V4.1 Flash. Vision means image input; it does not imply image generation. `Not verified` means that this reference does not establish support.

| Model | Recommended alias | Full GMI model ID | Streaming | Tool calling | Vision |
| --- | --- | --- | --- | --- | --- |
| DeepSeek V4.1 Flash | `deepseek-v4.1-flash` | `deepseek-ai/deepseek-v4.1-flash-1017` | Yes | Yes | Not verified |
| DeepSeek V4 Flash | `deepseek-v4-flash` | `deepseek-ai/DeepSeek-V4-Flash` | Yes | Yes | Not verified |
| DeepSeek V4 Pro | `deepseek-v4-pro` | `deepseek-ai/DeepSeek-V4-Pro` | Yes | Yes | Not verified |
| DeepSeek V3.2 | `deepseek-v3.2` | `deepseek-ai/DeepSeek-V3.2` | Yes | Yes | No |
| DeepSeek R1 0528 | `deepseek-r1` | `deepseek-ai/DeepSeek-R1-0528` | Yes | Yes | No |
| Claude Sonnet 4.5 | `claude-sonnet-4.5` | `anthropic/claude-sonnet-4.5` | Yes | Yes | Yes |
| Claude Sonnet 4.6 | `claude-sonnet-4.6` | `anthropic/claude-sonnet-4.6` | Yes | Yes | Yes |
| Claude Opus 4.5 | `claude-opus-4.5` | `anthropic/claude-opus-4.5` | Yes | Yes | Yes |
| Claude Opus 4.7 | `claude-opus-4.7` | `anthropic/claude-opus-4.7` | Yes | Yes | Yes |
| Claude Haiku 4.5 | `claude-haiku-4.5` | `anthropic/claude-haiku-4.5` | Yes | Yes | Yes |
| Gemini 3 Flash | `gemini-3-flash` | `google/gemini-3-flash-preview` | Yes | Yes | Yes |
| Gemini 3.1 Pro | `gemini-3.1-pro` | `google/gemini-3.1-pro-preview` | Yes | Yes | Yes |
| Gemma 4 26B A4B | `gemma-4` | `google/gemma-4-26b-a4b-it` | Yes | Yes | Yes |
| Kimi K2 Thinking | `kimi-k2-thinking` | `moonshotai/Kimi-K2-Thinking` | Yes | Yes | No |
| Kimi K2.6 | `kimi-k2.6` | `moonshotai/Kimi-K2.6` | Yes | Yes | Yes |
| Qwen3-VL 235B A22B | `qwen3-vl` | `Qwen/Qwen3-VL-235B-A22B-Instruct-FP8` | Yes | Yes | Yes |
| GLM 5.1 | `glm-5` | `zai-org/GLM-5.1-FP8` | Yes | Yes | No |
| Llama 4 Maverick | `llama-4` | `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8` | Yes | Yes | Yes |
| GPT-5 | `gpt-5` | `openai/gpt-5` | Yes | Yes | Yes |
| GPT-4o | `gpt-4o` | `openai/gpt-4o` | Yes | Yes | Yes |

Upstream references: [DeepSeek R1 0528](https://api-docs.deepseek.com/news/news250528/), [Claude](https://platform.claude.com/docs/en/models/overview), [Gemini](https://ai.google.dev/gemini-api/docs/models), [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it), [Kimi K2 Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking), [Kimi K2.6](https://huggingface.co/moonshotai/Kimi-K2.6), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct), [GLM 5.1](https://huggingface.co/zai-org/GLM-5.1), [Llama 4](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct), and [OpenAI](https://developers.openai.com/api/docs/models).

Alias registration does not guarantee current availability. Some IDs in this reference were absent from the catalog returned for the validation account on November 14, 2026. Check `list_gmi_models()` for IDs available to your account; GMI deployment support and parameters can differ from upstream capabilities. In particular, `glm-5` selects GLM **5.1**, and `gemma-4` and `llama-4` select the specific variants shown above.

`list_gmi_models()` returns each API model record with a normalized `context_length` integer or `None` when the API does not report a value. It recognizes positive integer `context_length`, `max_model_len`, `max_context_length`, and `context_window` fields in that order. It preserves other API metadata and does not infer missing context lengths from model families.

```python
from langchain_gmi import list_gmi_models

for model in list_gmi_models():
    print(model["id"], model["context_length"])
```

You can also call `list_gmi_models(api_key, base_url=..., timeout=30.0, client=httpx_client)`. A supplied HTTPX client stays open; internally created clients close after the request. HTTP errors raise `httpx.HTTPStatusError`, timeouts propagate, and malformed model-list responses raise `ValueError`. Discovery makes one request without automatic retries.

See [`examples/01_basic_chat.py`](https://github.com/dhruvil-codes/langchain-gmi/blob/main/examples/01_basic_chat.py) for chat, streaming, and discovery. GMI's [API reference](https://docs.gmicloud.ai/inference-engine/api-reference/llm-api-reference) documents `GET /v1/models` and `POST /v1/chat/completions`.

## Live validation

The integration was tested against GMI Cloud on November 14, 2026 with the catalog model `deepseek-ai/deepseek-v4.1-flash-1017`:

```python
llm = ChatGMI(model="deepseek-ai/deepseek-v4.1-flash-1017")
```

Model discovery, sync/async chat, sync/async streaming, tool calling, and Pydantic structured output passed. See the [validation record](https://github.com/dhruvil-codes/langchain-gmi/blob/main/docs/live-validation.md) for scope and dependency versions. These are functional checks, not performance benchmarks.

## How it fits together

```mermaid
flowchart LR
    A[Your application] --> B[LangChain ChatGMI]
    B -->|OpenAI-compatible chat request| C[GMI Cloud API]
    C --> D[Selected model]
    D -->|chat response or streamed chunks| C
    C --> B
    B --> A
    E[list_gmi_models] -->|GET /v1/models| C
```

## Development

From a checkout of this repository:

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
python -m build
twine check dist/*
```

Tests use mocked HTTP transports, with live HTTP blocked. CI checks Python 3.10 through 3.13 and a minimum LangChain dependency configuration. The MIT license is in [LICENSE](https://github.com/dhruvil-codes/langchain-gmi/blob/main/LICENSE).

## Links

- [GMI Cloud developers](https://www.gmicloud.ai/en/developers)
- [GMI Cloud inference API reference](https://docs.gmicloud.ai/inference-engine/api-reference/llm-api-reference)
- [LangChain chat models](https://docs.langchain.com/oss/python/langchain/models)
- [GMI Cloud console](https://console.gmicloud.ai/)
