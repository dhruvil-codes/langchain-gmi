"""Chat models backed by GMI Cloud's Chat Completions API."""

from typing import Any

import openai
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import Field, SecretStr

from langchain_gmi.models import DEFAULT_BASE_URL, DEFAULT_MODEL, resolve_model_name
from langchain_gmi.utils import resolve_api_key


def _reasoning_text(message: Any) -> str | None:
    for name in ("reasoning_content", "reasoning"):
        value = (
            message.get(name)
            if isinstance(message, dict)
            else getattr(message, name, None)
        )
        if isinstance(value, str) and value:
            return value
    return None


class ChatGMI(BaseChatOpenAI):
    """GMI chat with sync/async streaming, tools, and structured output.

    Set GMI_API_KEY or supply gmi_api_key (api_key is also accepted). All other
    options use BaseChatOpenAI semantics, including timeouts and retries.

    Reasoning text returned by the model is exposed as
    additional_kwargs["reasoning_content"].
    """

    gmi_api_key: SecretStr = Field(exclude=True, repr=False)

    def __init__(self, **kwargs: Any) -> None:
        # Normalize aliases before the OpenAI validator can read its environment.
        key_values = [
            kwargs.pop(name)
            for name in ("gmi_api_key", "api_key", "openai_api_key")
            if kwargs.get(name) is not None
        ]
        keys = [resolve_api_key(value) for value in key_values]
        if keys and any(key != keys[0] for key in keys[1:]):
            raise ValueError("Conflicting API key arguments")
        key = keys[0] if keys else resolve_api_key()
        for name in ("api_key", "openai_api_key"):
            kwargs.pop(name, None)
        kwargs["gmi_api_key"] = key
        kwargs["api_key"] = key

        base_url = kwargs.pop("base_url", None)
        api_base = kwargs.pop("openai_api_base", None)
        if base_url is not None and api_base is not None and base_url != api_base:
            raise ValueError("Conflicting base_url and openai_api_base arguments")
        kwargs["base_url"] = base_url if base_url is not None else api_base
        if kwargs["base_url"] is None:
            kwargs["base_url"] = DEFAULT_BASE_URL
        if not isinstance(kwargs["base_url"], str) or not kwargs["base_url"].strip():
            raise ValueError("base_url must be a nonempty string")

        model = kwargs.pop("model", None)
        model_name = kwargs.pop("model_name", None)
        if model is not None and model_name is not None and model != model_name:
            raise ValueError("Conflicting model and model_name arguments")
        kwargs["model"] = resolve_model_name(
            model
            if model is not None
            else model_name
            if model_name is not None
            else DEFAULT_MODEL
        )
        kwargs["metadata"] = {**(kwargs.get("metadata") or {}), "provider": "gmi-cloud"}
        super().__init__(**kwargs)

    def _create_chat_result(
        self,
        response: dict | openai.BaseModel,
        generation_info: dict | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        choices = (
            response["choices"] if isinstance(response, dict) else response.choices
        )
        for generation, choice in zip(result.generations, choices, strict=False):
            message = generation.message
            if not isinstance(message, AIMessage):
                continue
            message.response_metadata["model_provider"] = "gmi-cloud"
            reasoning = _reasoning_text(
                choice["message"] if isinstance(choice, dict) else choice.message
            )
            if reasoning:
                message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices")
        if generation is not None and choices:
            # langchain-core 0.3 concatenates repeated strings when merging chunks,
            # so only replace a provider that the parent class already set.
            if "model_provider" in generation.message.response_metadata:
                generation.message.response_metadata["model_provider"] = "gmi-cloud"
            reasoning = _reasoning_text(choices[0]["delta"])
            if reasoning:
                generation.message.additional_kwargs["reasoning_content"] = reasoning
        return generation

    @property
    def _llm_type(self) -> str:
        return "gmi-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Use GMI's environment variable when serializing secret references."""
        return {
            "gmi_api_key": "GMI_API_KEY",
            "openai_api_key": "GMI_API_KEY",
        }

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> dict:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "gmi-cloud"
        return params
