"""GMI model identifiers and model-discovery metadata."""

from typing import Any, TypedDict

DEFAULT_BASE_URL = "https://api.gmi-serving.com/v1"
DEFAULT_MODEL = "deepseek-v3.2"

MODEL_ALIASES: dict[str, str] = {
    # DeepSeek Series
    "deepseek-v4.1-flash": "deepseek-ai/deepseek-v4.1-flash-1017",
    "deepseek-v4-flash": "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-v3.2": "deepseek-ai/DeepSeek-V3.2",
    "deepseek-r1": "deepseek-ai/DeepSeek-R1-0528",
    # Anthropic Claude Series
    "claude-sonnet-4.5": "anthropic/claude-sonnet-4.5",
    "claude-sonnet-4.6": "anthropic/claude-sonnet-4.6",
    "claude-opus-4.5": "anthropic/claude-opus-4.5",
    "claude-opus-4.7": "anthropic/claude-opus-4.7",
    "claude-haiku-4.5": "anthropic/claude-haiku-4.5",
    # Google Gemini & Gemma
    "gemini-3-flash": "google/gemini-3-flash-preview",
    "gemini-3.1-pro": "google/gemini-3.1-pro-preview",
    "gemma-4": "google/gemma-4-26b-a4b-it",
    # Kimi / Moonshot Reasoning
    "kimi-k2-thinking": "moonshotai/Kimi-K2-Thinking",
    "kimi-k2.6": "moonshotai/Kimi-K2.6",
    # Qwen & GLM
    "qwen3-vl": "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8",
    "glm-5": "zai-org/GLM-5.1-FP8",
    # Meta Llama
    "llama-4": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    # OpenAI Series
    "gpt-5": "openai/gpt-5",
    "gpt-4o": "openai/gpt-4o",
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
