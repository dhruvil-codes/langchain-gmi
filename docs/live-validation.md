# Live validation

On November 14, 2026, the package was tested against `https://api.gmi-serving.com/v1` using a private API key supplied by the maintainer. The key is not part of the source, release artifacts, or this record.

The selected catalog model was `deepseek-ai/deepseek-v4.1-flash-1017`. Discovery returned 75 models and reported `context_length=1048575` for the selected model. These values are a snapshot of that account's response.

| Check | Result | Observed behavior |
| --- | --- | --- |
| Model discovery | Passed | Authenticated `GET /v1/models` returned the catalog |
| Sync chat | Passed | `invoke` returned `OK` with finish reason `stop` |
| Async chat | Passed | `ainvoke` returned `OK` |
| Sync streaming | Passed | Streamed content assembled to `OK` |
| Async streaming | Passed | Async streamed content assembled to `OK` |
| Tool calling | Passed | Forced `Add` tool call returned arguments `a=2, b=3` |
| Structured output | Passed | Default function-calling strategy parsed `Answer(answer=5)` with no parsing error |

Live requests used `max_tokens=1024`, a 60-second timeout, and no automatic retries. The environment used Python 3.13.11, `langchain-openai==1.8.0`, `langchain-core==1.8.0`, `pydantic==2.14.3`, `httpx==0.28.1`, and `openai==3.51.0`.

Separately, all 73 offline tests passed under the current dependency configuration and under Python 3.11.11 with `langchain-openai==0.2.0`, `langchain-core==0.3.0`, `pydantic==2.5.2`, `httpx==0.27.0`, and `openai==1.40.0`. Ruff lint and format checks passed, and wheel and source distributions built successfully.

These checks establish basic functional compatibility for this model and account at the time of testing. They do not measure latency, throughput, GPU hardware, reliability under load, or feature support across every model.
