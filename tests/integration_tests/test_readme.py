"""Run every Python example in the README against real sandboxes."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import deepagents
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolCall

pytestmark = pytest.mark.skipif(not os.environ.get("LUXOR_API_KEY"), reason="LUXOR_API_KEY is not set")

README = (Path(__file__).parents[2] / "README.md").read_text()
AGENT, BACKEND, SETTINGS = re.findall(r"```python\n(.*?)```", README, re.DOTALL)


class ScriptedModel(GenericFakeChatModel):
    """Replays messages, so the agent example needs no model key."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedModel:  # noqa: ARG002
        return self


def _call(name: str, **args: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[ToolCall(name=name, args=args, id=name)])


def _run(example: str) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(example, namespace)  # noqa: S102 - our own README
    return namespace


def test_agent_example(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    create = deepagents.create_deep_agent
    script = [
        _call("write_file", file_path="/tmp/primes.py", content="print([2, 3, 5])\n"),
        _call("execute", command="python3 /tmp/primes.py"),
        AIMessage(content="Done."),
    ]
    model = ScriptedModel(messages=iter(script))
    monkeypatch.setattr(deepagents, "create_deep_agent", lambda **kwargs: create(**{**kwargs, "model": model}))

    messages = _run(AGENT)["result"]["messages"]

    outputs = {message.name: message.content for message in messages if message.type == "tool"}
    assert "[2, 3, 5]" in outputs["execute"]
    assert "exit code 0" in outputs["execute"]
    assert capsys.readouterr().out == "Done.\n"


def test_backend_example(capsys: pytest.CaptureFixture[str]) -> None:
    _run(BACKEND)
    assert capsys.readouterr().out == "hello\n 0\n"


def test_settings_example(capsys: pytest.CaptureFixture[str]) -> None:
    sandbox = _run(SETTINGS)["sandbox"]
    assert capsys.readouterr().out == f"{sandbox.id}\n"
