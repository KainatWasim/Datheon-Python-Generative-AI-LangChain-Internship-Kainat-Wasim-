"""Offline tests: tools and the agent loop (no API key or network needed).

The scripted model below only checks the plumbing. It does not test
Gemini's ability to choose tools.
"""

import sys

import pytest
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)
from langchain_core.messages import AIMessage

import main
from agent import Agent
from config import ConfigError, load_settings

from tools.calculator import calculator, safe_calculate
from tools.file_reader import file_reader, read_data_file

search_module = sys.modules["tools.web_search"]


@pytest.mark.parametrize("expression, expected", [
    ("(250 * 4) + 150", 1150), ("2^10", 1024), ("7 / 2", 3.5),
    ("-3 + 5 - 1", 1),
])
def test_calculator(expression, expected):
    assert safe_calculate(expression) == expected


@pytest.mark.parametrize("expression", [
    "__import__('os').system('dir')", "abs(1)", "a + 1", "9**9**9",
    "(-8)**0.5", "1e999", "True + 1", "", "2 +",
])
def test_calculator_rejects_unsafe_input(expression):
    assert calculator.invoke({"expression": expression}).startswith("Error")


def test_divide_by_zero():
    assert "zero" in calculator.invoke({"expression": "1/0"})


def test_read_sample():
    assert "LangChain" in read_data_file("sample.txt")
    assert "LangChain" in read_data_file("data/sample.txt")


@pytest.mark.parametrize("name", [
    "../config.py", "..\\.env", "/etc/passwd", "C:\\Windows\\win.ini",
    "notes.pdf", "missing.txt", "",
])
def test_file_reader_blocks(name):
    assert file_reader.invoke({"filename": name}).startswith("Error")


def test_search_formatting_and_failure(monkeypatch):
    class Fake:
        def __init__(self, **kwargs):
            pass

        def text(self, query, max_results):
            return [{"title": "T", "body": "B", "href": "https://x.test"}]

    monkeypatch.setattr(search_module, "DDGS", Fake)
    result = search_module.web_search.invoke({"query": "ai"})
    assert "https://x.test" in result

    def broken(**kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(search_module, "DDGS", broken)
    result = search_module.web_search.invoke({"query": "ai"})
    assert result.startswith("Error")


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_agent_multi_step_loop():
    def call(name, args, call_id):
        return AIMessage(content="", tool_calls=[
            {"name": name, "args": args, "id": call_id}
        ])

    model = ScriptedModel(messages=iter([
        call("file_reader", {"filename": "sample.txt"}, "1"),
        call("calculator", {"expression": "1/0"}, "2"),
        AIMessage(content="done"),
    ]))
    events = list(Agent(model).run("test"))
    assert [e.kind for e in events] == [
        "action", "observation", "action", "observation", "answer",
    ]
    assert events[1].ok and not events[3].ok
    assert events[-1].text == "done"


def test_step_limit():
    looping = (
        AIMessage(content="", tool_calls=[
            {"name": "calculator", "args": {"expression": "1"}, "id": str(i)}
        ]) for i in range(100)
    )
    events = list(Agent(ScriptedModel(messages=looping), 5).run("loop"))
    assert "step limit" in events[-1].text


def test_missing_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(ConfigError):
        load_settings()


def test_friendly_errors():
    assert "API key" in main.friendly_error(Exception("API key not valid"))
    assert "timed out" in main.friendly_error(TimeoutError("timed out"))
