"""Check offline that the README examples terminate a sandbox that fails to start."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from luxor_ai import Client, Sandbox, SandboxError, WaitReadyFailedError

EXAMPLES = re.findall(r"```python\n(.*?)```", (Path(__file__).parents[2] / "README.md").read_text(), re.DOTALL)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Replace the SDK's transport with one whose sandboxes never become ready."""
    sdk: Any = sys.modules[Client.__module__]
    created = sdk.pb.CreateSessionResponse(session=sdk.pb.SandboxSession(id="sbx-123"))
    transport = Mock()
    transport.create_session.return_value = created
    transport.wait_session.side_effect = SandboxError("failed to start")
    transport.terminate_session.return_value = sdk.pb.TerminateSessionResponse()
    monkeypatch.setattr(sdk, "GrpcSandboxRPC", lambda _config: transport)
    monkeypatch.setenv("LUXOR_API_KEY", "lx_test")
    return transport


def test_waiting_in_create_leaves_the_sandbox(api: Any) -> None:
    # Why the examples pass `wait=False`. If this fails, they no longer need to.
    with pytest.raises(WaitReadyFailedError), Sandbox.create():
        pass
    api.create_session.assert_called_once()
    api.terminate_session.assert_not_called()


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_terminate_a_sandbox_that_fails_to_start(api: Any, example: str) -> None:
    with pytest.raises(SandboxError, match="failed to start"):
        exec(example, {})  # noqa: S102 - our own README
    api.create_session.assert_called_once()
    assert [call.args[0].session_id for call in api.terminate_session.call_args_list] == ["sbx-123"]
