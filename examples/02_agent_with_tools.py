"""A small, bounded tool-calling loop using only langchain-core tools.

DuckDuckGo Instant Answer provides short summaries rather than full search
results. It may return no results for many queries.

Set ``GMI_API_KEY`` before running. Network requests happen only when ``main``
is called.
"""

from __future__ import annotations

import json
from typing import Literal

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from langchain_gmi import ChatGMI


@tool
def calculator(
    a: float,
    b: float,
    operation: Literal["add", "subtract", "multiply", "divide"],
) -> float:
    """Calculate a + b, a - b, a * b, or a / b."""
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by zero.")
        return a / b
    raise ValueError("Unsupported operation.")


@tool
def web_search(query: str) -> str:
    """Look up a short summary using DuckDuckGo Instant Answer."""
    response = httpx.get(
        "https://api.duckduckgo.com/",
        params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
        timeout=10.0,
    )
    response.raise_for_status()
    data = response.json()

    snippets: list[str] = []
    abstract = data.get("AbstractText")
    if abstract:
        snippets.append(abstract)
    for topic in data.get("RelatedTopics", []):
        if isinstance(topic, dict) and topic.get("Text"):
            snippets.append(topic["Text"])
        if len(snippets) >= 5:
            break
    return (
        "\n".join(snippets)
        if snippets
        else "No instant-answer summary found for this query."
    )


def run_agent(question: str, *, max_turns: int = 5) -> str:
    """Run a short tool loop and stop after at most ``max_turns`` model calls."""
    tools = [calculator, web_search]
    tools_by_name = {item.name: item for item in tools}
    model = ChatGMI(model="deepseek-v4.1-flash").bind_tools(tools)
    messages: list[BaseMessage] = [HumanMessage(content=question)]

    for _ in range(max_turns):
        response = model.invoke(messages)
        if not isinstance(response, AIMessage):
            raise TypeError("Expected an AIMessage response from ChatGMI.")
        messages.append(response)

        if not response.tool_calls:
            return str(response.content)

        for call in response.tool_calls:
            tool_fn = tools_by_name.get(call["name"])
            if tool_fn is None:
                result = f"Unknown tool: {call['name']}"
            else:
                try:
                    result = tool_fn.invoke(call["args"])
                except Exception as exc:
                    result = f"Tool error: {type(exc).__name__}: {exc}"
            messages.append(
                ToolMessage(
                    content=json.dumps(result, default=str),
                    tool_call_id=call["id"],
                )
            )

    return "Stopped after reaching the maximum number of model turns."


def main() -> None:
    print(run_agent("Find a useful fact about GMI Cloud, then calculate 23 times 19."))


if __name__ == "__main__":
    main()
