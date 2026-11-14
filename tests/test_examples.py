"""Check that examples import offline and execute their tool loop safely."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage


@pytest.fixture
def agent_example():
    path = Path(__file__).parents[1] / "examples" / "02_agent_with_tools.py"
    spec = importlib.util.spec_from_file_location("gmi_agent_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("add", 9.0),
        ("subtract", 3.0),
        ("multiply", 18.0),
        ("divide", 2.0),
    ],
)
def test_calculator(agent_example, operation, expected):
    assert (
        agent_example.calculator.invoke(
            {
                "a": 6.0,
                "b": 3.0,
                "operation": operation,
            }
        )
        == expected
    )


def test_calculator_rejects_division_by_zero(agent_example):
    with pytest.raises(ValueError, match="zero"):
        agent_example.calculator.invoke({"a": 1, "b": 0, "operation": "divide"})


def test_agent_returns_tool_result_to_model(agent_example, monkeypatch):
    model = Mock()
    model.bind_tools.return_value = model

    def invoke(messages):
        if len(messages) == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {
                            "a": 6.0,
                            "b": 7.0,
                            "operation": "multiply",
                        },
                        "id": "call_calc",
                        "type": "tool_call",
                    }
                ],
            )
        assert isinstance(messages[-1], ToolMessage)
        assert messages[-1].tool_call_id == "call_calc"
        assert messages[-1].content == "42.0"
        return AIMessage(content="The answer is 42.")

    model.invoke.side_effect = invoke
    monkeypatch.setattr(agent_example, "ChatGMI", lambda **kwargs: model)
    assert agent_example.run_agent("6 times 7?") == "The answer is 42."


def test_agent_stops_at_limit(agent_example, monkeypatch):
    model = Mock()
    model.bind_tools.return_value = model
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "unknown",
                "args": {},
                "id": "call_unknown",
                "type": "tool_call",
            }
        ],
    )
    monkeypatch.setattr(agent_example, "ChatGMI", lambda **kwargs: model)
    assert "maximum" in agent_example.run_agent("test", max_turns=2)
    assert model.invoke.call_count == 2
