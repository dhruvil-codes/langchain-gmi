# Changelog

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
