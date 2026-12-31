"""Luxor sandbox backend for Deep Agents."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox
from luxor_ai import PermissionDeniedError, SandboxError

if TYPE_CHECKING:
    from luxor_ai import Sandbox

# The status that `timeout(1)` and other Deep Agents backends use.
_TIMEOUT_EXIT_CODE = 124

# Per stream. Keeps a runaway command from filling the caller's memory.
_MAX_OUTPUT_BYTES = 10 * 1024 * 1024


class LuxorSandbox(BaseSandbox):
    """Deep Agents backend that runs commands and file operations in a Luxor sandbox.

    The caller creates the sandbox and terminates it. `BaseSandbox` builds the
    other file operations (`ls`, `read`, `write`, `edit`, `delete`, `grep`,
    `glob`) and the async methods on the methods defined here.
    """

    def __init__(self, *, sandbox: Sandbox, timeout: int = 30 * 60) -> None:
        """Wrap an existing Luxor sandbox.

        Args:
            sandbox: Sandbox to run in.
            timeout: Seconds a command may run when `execute()` is called
                without a timeout. 0 means no limit.
        """
        self._sandbox = sandbox
        self._default_timeout = timeout

    @property
    def id(self) -> str:
        """Return the sandbox ID."""
        return self._sandbox.id

    @cached_property
    def _user(self) -> str | None:
        """Account that commands run as, or `None` if it has no name.

        `Sandbox.fs` refuses paths outside the home directory, `/tmp` included,
        unless a call names a user. Naming the sandbox's own user lifts that
        limit and applies the same file permissions that commands get.
        """
        result = self._sandbox.exec("id", "-un")
        return result.stdout_text.strip() if result.ok else None

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Run a command in a bash login shell.

        Errors from the sandbox itself, such as a terminated sandbox, are raised
        as `luxor_ai.SandboxError`: the agent cannot fix them.

        Args:
            command: Shell command to run.
            timeout: Seconds the command may run. `None` uses the default from
                the constructor and 0 means no limit.

        Returns:
            Stdout followed by any stderr in a `<stderr>` tag, and the exit code.
            A command that times out returns its output so far and exit code 124.
        """
        if timeout is None:
            timeout = self._default_timeout
        result = self._sandbox.shell(command, timeout=timeout, max_output_bytes=_MAX_OUTPUT_BYTES)

        output = result.stdout_text
        if stderr := result.stderr_text.strip():
            output += f"\n<stderr>{stderr}</stderr>"
        exit_code = result.exit_code
        if result.timed_out:
            output = f"Command timed out after {timeout} seconds\n{output}"
            exit_code = _TIMEOUT_EXIT_CODE
        elif result.signal:
            output = f"Command stopped by signal: {result.signal}\n{output}"
        return ExecuteResponse(
            output=output,
            exit_code=exit_code,
            truncated=result.stdout_truncated or result.stderr_truncated,
        )

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write files, creating missing parent directories.

        Args:
            files: Pairs of absolute path and content.

        Returns:
            One response per file, in order. A failed file does not stop the rest.
        """
        return [FileUploadResponse(path=path, error=self._write(path, content)) for path, content in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read files.

        Args:
            paths: Absolute paths.

        Returns:
            One response per path, in order. A failed file does not stop the rest.
        """
        return [self._read(path) for path in paths]

    def _write(self, path: str, content: bytes) -> FileOperationError | str | None:
        if not path.startswith("/"):
            return INVALID_PATH
        try:
            self._sandbox.fs.write_bytes(path, content, user=self._user)
        except SandboxError as err:
            return _file_error(err)
        return None

    def _read(self, path: str) -> FileDownloadResponse:
        if not path.startswith("/"):
            return FileDownloadResponse(path=path, error=INVALID_PATH)
        try:
            content = self._sandbox.fs.read_bytes(path, user=self._user)
        except SandboxError as err:
            return FileDownloadResponse(path=path, error=_file_error(err))
        return FileDownloadResponse(path=path, content=content)


def _file_error(err: SandboxError) -> FileOperationError | str:
    """Map an SDK error to a Deep Agents error code, or to its message if none fits."""
    if isinstance(err, PermissionDeniedError):
        return PERMISSION_DENIED
    # The SDK's own FileNotFoundError also subclasses the builtin.
    if isinstance(err, FileNotFoundError):
        return FILE_NOT_FOUND
    # The SDK has no type for this one. The message ends with the system error.
    if str(err).endswith(": is a directory"):
        return IS_DIRECTORY
    return str(err)
