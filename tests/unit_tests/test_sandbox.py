"""Offline tests of how `LuxorSandbox` calls the SDK and maps its results."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import pytest
from luxor_ai import (
    CommandResult,
    InvalidArgumentError,
    PermissionDeniedError,
    SandboxError,
    SessionTerminatedError,
)
from luxor_ai import FileNotFoundError as LuxorFileNotFoundError

from langchain_luxor import LuxorSandbox


def command_result(**fields: Any) -> CommandResult:
    return CommandResult(**{"argv": ["bash"], "exit_code": 0, **fields})


@pytest.fixture
def sdk() -> Any:
    sandbox = Mock(id="sbx-123")
    sandbox.exec.return_value = command_result(stdout=b"someone\n")
    return sandbox


@pytest.fixture
def backend(sdk: Any) -> LuxorSandbox:
    return LuxorSandbox(sandbox=sdk)


def test_id(backend: LuxorSandbox) -> None:
    assert backend.id == "sbx-123"


@pytest.mark.parametrize(
    ("fields", "output", "exit_code"),
    [
        ({"stdout": b"out\n"}, "out\n", 0),
        ({"stdout": b"out\n", "stderr": b"warn\n", "exit_code": 2}, "out\n\n<stderr>warn</stderr>", 2),
        ({"stderr": b"boom\n", "exit_code": 1}, "\n<stderr>boom</stderr>", 1),
        ({"stdout": b"\xff\n"}, "�\n", 0),
        ({"stdout": b"a\n", "exit_code": -1, "timed_out": True}, "Command timed out after 1800 seconds\na\n", 124),
        ({"exit_code": -1, "signal": "killed"}, "Command stopped by signal: killed\n", -1),
    ],
)
def test_execute_result(backend: LuxorSandbox, sdk: Any, fields: Any, output: str, exit_code: int) -> None:
    sdk.shell.return_value = command_result(**fields)

    result = backend.execute("cmd")

    assert (result.output, result.exit_code, result.truncated) == (output, exit_code, False)


@pytest.mark.parametrize("stream", ["stdout_truncated", "stderr_truncated"])
def test_execute_reports_truncation(backend: LuxorSandbox, sdk: Any, stream: str) -> None:
    sdk.shell.return_value = command_result(**{stream: True})
    assert backend.execute("cmd").truncated is True


@pytest.mark.parametrize(("argument", "expected"), [(None, 42), (5, 5), (0, 0)])
def test_execute_timeout_argument(sdk: Any, argument: int | None, expected: int) -> None:
    sdk.shell.return_value = command_result()

    LuxorSandbox(sandbox=sdk, timeout=42).execute("cmd", timeout=argument)

    assert sdk.shell.call_args.kwargs["timeout"] == expected


def test_execute_raises_sandbox_errors(backend: LuxorSandbox, sdk: Any) -> None:
    sdk.shell.side_effect = SessionTerminatedError("gone")
    with pytest.raises(SandboxError, match="gone"):
        backend.execute("cmd")


FILE_ERRORS = [
    (PermissionDeniedError("open /x: permission denied"), "permission_denied"),
    (LuxorFileNotFoundError("open /x: no such file or directory"), "file_not_found"),
    (InvalidArgumentError("open /x: is a directory"), "is_directory"),
    (InvalidArgumentError("open /x/y: not a directory"), "open /x/y: not a directory"),
    (SandboxError("no space left on device"), "no space left on device"),
]


@pytest.mark.parametrize(("raised", "error"), FILE_ERRORS)
def test_upload_continues_after_an_error(backend: LuxorSandbox, sdk: Any, raised: Exception, error: str) -> None:
    sdk.fs.write_bytes.side_effect = [raised, None]

    responses = backend.upload_files([("relative", b""), ("/bad", b""), ("/good", b"x")])

    assert [(r.path, r.error) for r in responses] == [("relative", "invalid_path"), ("/bad", error), ("/good", None)]


@pytest.mark.parametrize(("raised", "error"), FILE_ERRORS)
def test_download_continues_after_an_error(backend: LuxorSandbox, sdk: Any, raised: Exception, error: str) -> None:
    sdk.fs.read_bytes.side_effect = [raised, b"x"]

    responses = backend.download_files(["relative", "/bad", "/good"])

    assert [(r.path, r.content, r.error) for r in responses] == [
        ("relative", None, "invalid_path"),
        ("/bad", None, error),
        ("/good", b"x", None),
    ]


def test_file_calls_name_the_sandbox_user(backend: LuxorSandbox, sdk: Any) -> None:
    sdk.fs.read_bytes.return_value = b""

    backend.upload_files([("/tmp/a", b"a"), ("/tmp/b", b"b")])
    backend.download_files(["/tmp/a"])

    assert {call.kwargs["user"] for call in sdk.fs.method_calls} == {"someone"}
    sdk.exec.assert_called_once_with("id", "-un")


def test_file_calls_without_a_user_name(backend: LuxorSandbox, sdk: Any) -> None:
    sdk.exec.return_value = command_result(stdout=b"1234\n", exit_code=1)
    backend.upload_files([("/tmp/a", b"a")])
    sdk.fs.write_bytes.assert_called_once_with("/tmp/a", b"a", user=None)


async def test_async_methods(backend: LuxorSandbox, sdk: Any) -> None:
    sdk.shell.return_value = command_result(stdout=b"out")
    sdk.fs.read_bytes.return_value = b"x"

    assert (await backend.aexecute("cmd", timeout=3)).output == "out"
    assert (await backend.aupload_files([("/a", b"x")]))[0].error is None
    assert (await backend.adownload_files(["/a"]))[0].content == b"x"
