import pytest

from langchain_gmi import ChatGMI
from langchain_gmi.models import MODEL_ALIASES, resolve_model_name

EXPECTED_ALIASES = {
    "deepseek-v4.1-flash": "deepseek-ai/deepseek-v4.1-flash-1017",
    "deepseek-v4-flash": "deepseek-ai/DeepSeek-V4-Flash",
    "deepseek-v4-pro": "deepseek-ai/DeepSeek-V4-Pro",
    "deepseek-v3.2": "deepseek-ai/DeepSeek-V3.2",
    "deepseek-r1": "deepseek-ai/DeepSeek-R1-0528",
    "claude-sonnet-4.5": "anthropic/claude-sonnet-4.5",
    "claude-sonnet-4.6": "anthropic/claude-sonnet-4.6",
    "claude-opus-4.5": "anthropic/claude-opus-4.5",
    "claude-opus-4.7": "anthropic/claude-opus-4.7",
    "claude-haiku-4.5": "anthropic/claude-haiku-4.5",
    "gemini-3-flash": "google/gemini-3-flash-preview",
    "gemini-3.1-pro": "google/gemini-3.1-pro-preview",
    "gemma-4": "google/gemma-4-26b-a4b-it",
    "kimi-k2-thinking": "moonshotai/Kimi-K2-Thinking",
    "kimi-k2.6": "moonshotai/Kimi-K2.6",
    "qwen3-vl": "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8",
    "glm-5": "zai-org/GLM-5.1-FP8",
    "llama-4": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
    "gpt-5": "openai/gpt-5",
    "gpt-4o": "openai/gpt-4o",
}


def test_alias_catalog_matches_specification() -> None:
    assert MODEL_ALIASES == EXPECTED_ALIASES


@pytest.mark.parametrize(("alias", "expected"), EXPECTED_ALIASES.items())
def test_alias_expansion(alias: str, expected: str) -> None:
    assert resolve_model_name(alias) == expected
    assert ChatGMI(gmi_api_key="key", model=alias).model_name == expected


@pytest.mark.parametrize(
    "model",
    [
        "provider/custom-id",
        "gmi/my-org/model",
        "arbitrary",
        "gmi/deepseek-ai/DeepSeek-V3.2",
        *EXPECTED_ALIASES.values(),
    ],
)
def test_unknown_ids_are_preserved(model: str) -> None:
    assert resolve_model_name(model) == model
    assert ChatGMI(gmi_api_key="key", model=model).model_name == model


def test_constructor_model_aliases_and_custom_base_urls() -> None:
    assert ChatGMI(gmi_api_key="key").model_name == EXPECTED_ALIASES["deepseek-v3.2"]
    assert (
        ChatGMI(gmi_api_key="key", model_name="gpt-5").model_name
        == EXPECTED_ALIASES["gpt-5"]
    )
    assert (
        ChatGMI(
            gmi_api_key="key", base_url="https://custom.test/v1"
        ).root_client.base_url.host
        == "custom.test"
    )
    assert (
        ChatGMI(
            gmi_api_key="key", openai_api_base="https://alias.test/v1"
        ).root_client.base_url.host
        == "alias.test"
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gmi_api_key": "key", "model": "gpt-5", "model_name": "claude-opus-4.5"},
        {
            "gmi_api_key": "key",
            "base_url": "https://one.test/v1",
            "openai_api_base": "https://two.test/v1",
        },
        {"gmi_api_key": "one", "api_key": "two"},
    ],
)
def test_conflicting_constructor_aliases_raise(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="Conflicting"):
        ChatGMI(**kwargs)


@pytest.mark.parametrize("model", ["", "  "])
def test_empty_model_is_rejected(model: str) -> None:
    with pytest.raises(ValueError):
        ChatGMI(gmi_api_key="key", model=model)
