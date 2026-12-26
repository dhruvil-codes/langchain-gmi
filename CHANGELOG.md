# Changelog

## Unreleased

- Keep model reasoning in `additional_kwargs["reasoning_content"]` for sync, async,
  and streaming calls; previously it was dropped. Streaming needs
  `langchain-openai` 0.3.5 or newer. Response messages now report
  `model_provider="gmi-cloud"` so `content_blocks` includes the reasoning.
- Expand the catalog to 20 convenience aliases using GMI's unprefixed model IDs.
- Update the README model reference and examples to use DeepSeek V4.1 Flash.
- Preserve arbitrary raw IDs, including legacy `gmi/` IDs, without modification.

## 0.1.0 - 2026-11-14

Initial release of the community LangChain integration for GMI Cloud.

- `ChatGMI` with GMI authentication and endpoint defaults.
- Six convenience model aliases and arbitrary raw model IDs.
- Sync and async chat and streaming through Chat Completions.
- OpenAI-style tool calling and Pydantic structured output.
- Provider metadata for LangChain runs.
- `list_gmi_models` with API metadata and normalized context lengths.
- Offline tests, examples, MIT license, and CI configuration.

Live functional checks passed with `deepseek-ai/deepseek-v4.1-flash-1017`.
