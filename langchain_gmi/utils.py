"""Authentication and model discovery for GMI Cloud."""

import os
from contextlib import nullcontext

import httpx
from pydantic import SecretStr

from langchain_gmi.models import DEFAULT_BASE_URL, GMIModelInfo, normalize_model_info


def resolve_api_key(api_key: str | SecretStr | None = None) -> SecretStr:
    """Resolve only GMI credentials; never fall back to OPENAI_API_KEY."""
    value = os.environ.get("GMI_API_KEY") if api_key is None else api_key
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Set GMI_API_KEY or pass a nonempty gmi_api_key/api_key")
    if value != value.strip() or any(char.isspace() for char in value):
        raise ValueError("GMI API keys must not contain whitespace")
    return SecretStr(value)


def list_gmi_models(
    api_key: str | SecretStr | None = None,
    *,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 30.0,
    client: httpx.Client | None = None,
) -> list[GMIModelInfo]:
    """GET /models and preserve metadata, adding context_length (or None).

    Credentials default to GMI_API_KEY. HTTP, timeout, and JSON decoding errors
    propagate to callers. Malformed model-list envelopes raise ValueError.
    An injected client remains open; otherwise this function closes its client.
    """
    key = resolve_api_key(api_key)
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a nonempty string")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    context = nullcontext(client) if client is not None else httpx.Client()
    with context as http_client:
        response = http_client.get(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {key.get_secret_value()}"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Expected a GMI models response with a data list")
    if not all(isinstance(model, dict) for model in payload["data"]):
        raise ValueError("Expected each GMI model to be an object")
    return [normalize_model_info(model) for model in payload["data"]]
