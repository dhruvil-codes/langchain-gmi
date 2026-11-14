"""GMI model identifiers and model-discovery metadata."""

from typing import Any, TypedDict

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_MODEL = "deepseek-v3.2"

MODEL_ALIASES: dict[str, str] = {
    "deepseek-v3.2": "gmi/deepseek-ai/DeepSeek-V3.2",
    "claude-sonnet-4.5": "gmi/anthropic/claude-sonnet-4.5",
    "claude-opus-4.5": "gmi/anthropic/claude-opus-4.5",
    "qwen3-vl": "gmi/Qwen/Qwen3-VL-235B-A22B-Instruct-FP8",
    "gpt-5": "gmi/openai/gpt-5",
    "gemini-3-flash": "gmi/google/gemini-3-flash-preview",
}


class GMIModelInfo(TypedDict):
    """Normalized discovery fields; additional API metadata is preserved."""

    id: str
    context_length: int | None


def resolve_model_name(model: str) -> str:
    """Expand a known alias, leaving arbitrary nonempty model IDs untouched."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    return MODEL_ALIASES.get(model, model)


def normalize_model_info(model: dict[str, Any]) -> GMIModelInfo:
    """Normalize known context-length keys without guessing deployment limits."""
    if not isinstance(model.get("id"), str) or not model["id"].strip():
        raise ValueError("Each GMI model must have a nonempty string id")
    context_length = None
    for key in (
        "context_length",
        "max_model_len",
        "max_context_length",
        "context_window",
    ):
        value = model.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            context_length = value
            break
    return {**model, "context_length": context_length}
