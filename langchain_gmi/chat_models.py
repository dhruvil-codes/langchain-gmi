"""Chat models backed by GMI Cloud's Chat Completions API."""

from typing import Any

from langchain_openai.chat_models.base import BaseChatOpenAI
from pydantic import Field, SecretStr

from langchain_gmi.models import DEFAULT_BASE_URL, DEFAULT_MODEL, resolve_model_name
from langchain_gmi.utils import resolve_api_key


class ChatGMI(BaseChatOpenAI):
    """GMI chat with sync/async streaming, tools, and structured output.

    Set GMI_API_KEY or supply gmi_api_key (api_key is also accepted). All other
    options use BaseChatOpenAI semantics, including timeouts and retries.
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
