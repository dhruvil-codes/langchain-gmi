"""Ensure the test suite cannot send real HTTP requests."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    for name in (
        "GMI_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_API_BASE",
        "OPENAI_BASE_URL",
        "OPENAI_PROXY",
        "OPENAI_ORG_ID",
        "OPENAI_ORGANIZATION",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_GATEWAY_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    def fail_http(*args, **kwargs):
        raise AssertionError("Real HTTP requests are forbidden in unit tests")

    async def fail_async_http(*args, **kwargs):
        fail_http()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail_http)
    monkeypatch.setattr(
        httpx.AsyncHTTPTransport, "handle_async_request", fail_async_http
    )
