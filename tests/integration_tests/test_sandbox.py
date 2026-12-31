"""LangChain's standard sandbox suite, and Luxor's own cases, against a real sandbox."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
from langchain_tests.integration_tests import SandboxIntegrationTests
from luxor_ai import Sandbox, SandboxError

from langchain_luxor import LuxorSandbox

if TYPE_CHECKING:
    from collections.abc import Iterator

    from deepagents.backends.protocol import SandboxBackendProtocol

pytestmark = pytest.mark.skipif(not os.environ.get("LUXOR_API_KEY"), reason="LUXOR_API_KEY is not set")

# langchain-tests 1.2.0 checks behavior that Deep Agents has since changed. Any
# backend built on BaseSandbox fails these. Strict, so a fixed suite tells us.
_outdated = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="https://github.com/langchain-ai/langchain/issues/41511 and 39948",
)


def _create(max_duration: int) -> Sandbox:
    # Callers wait inside their `with` block, so a failed start is cleaned up too.
    return Sandbox.create(wait=False, name="langchain-luxor-tests", allow_inbound=False, max_duration=max_duration)


# The standard suite defines class-scoped fixtures as instance methods.
@pytest.mark.filterwarnings("ignore::pytest.PytestRemovedIn10Warning")
class TestLuxorSandbox(SandboxIntegrationTests):
    # Deep Agents returns absolute paths.
    test_glob = _outdated(SandboxIntegrationTests.test_glob)
    test_glob_basic_pattern = _outdated(SandboxIntegrationTests.test_glob_basic_pattern)
    test_glob_hidden_files_explicitly = _outdated(SandboxIntegrationTests.test_glob_hidden_files_explicitly)
    test_glob_with_character_class = _outdated(SandboxIntegrationTests.test_glob_with_character_class)
    test_glob_with_question_mark = _outdated(SandboxIntegrationTests.test_glob_with_question_mark)
    # Deep Agents returns files only.
    test_glob_with_directories = _outdated(SandboxIntegrationTests.test_glob_with_directories)
    # Deep Agents overwrites.
    test_write_existing_file_fails = _outdated(SandboxIntegrationTests.test_write_existing_file_fails)

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[SandboxBackendProtocol]:
        with _create(max_duration=30 * 60) as sandbox:
            sandbox.wait_ready()
            yield LuxorSandbox(sandbox=sandbox)

    def test_glob_returns_absolute_file_paths(
        self, sandbox_backend: SandboxBackendProtocol, sandbox_test_root: str
    ) -> None:
        sandbox_backend.write(f"{sandbox_test_root}/dir/a b.py", "x")
        sandbox_backend.write(f"{sandbox_test_root}/c.txt", "x")
        result = sandbox_backend.glob("**/*.py", path=sandbox_test_root)
        assert [match["path"] for match in result.matches or []] == [f"{sandbox_test_root}/dir/a b.py"]

    def test_write_replaces_an_existing_file(
        self, sandbox_backend: SandboxBackendProtocol, sandbox_test_root: str
    ) -> None:
        path = f"{sandbox_test_root}/file.txt"
        assert sandbox_backend.write(path, "a longer first version").error is None
        assert sandbox_backend.write(path, "second").error is None
        assert sandbox_backend.download_files([path])[0].content == b"second"

    def test_execute_stderr_and_exit_code(self, sandbox_backend: SandboxBackendProtocol) -> None:
        result = sandbox_backend.execute("echo out; echo err >&2; exit 3")
        assert (result.output, result.exit_code) == ("out\n\n<stderr>err</stderr>", 3)

    def test_execute_timeout(self, sandbox_backend: SandboxBackendProtocol) -> None:
        result = sandbox_backend.execute("echo before; sleep 60", timeout=1)
        assert (result.output, result.exit_code) == ("Command timed out after 1 seconds\nbefore\n", 124)

    def test_execute_signal(self, sandbox_backend: SandboxBackendProtocol) -> None:
        result = sandbox_backend.execute("kill -KILL $$")
        assert "signal: killed" in result.output
        assert result.exit_code != 0

    def test_execute_truncates(self, sandbox_backend: SandboxBackendProtocol) -> None:
        result = sandbox_backend.execute("yes | head -c 11000000")
        assert len(result.output) == 10 * 1024 * 1024
        assert result.truncated is True
        assert result.exit_code == 0

    def test_files_have_the_same_owner_as_command_output(
        self, sandbox_backend: SandboxBackendProtocol, sandbox_test_root: str
    ) -> None:
        sandbox_backend.upload_files([(f"{sandbox_test_root}/uploaded", b"x")])
        result = sandbox_backend.execute(
            f"cd {sandbox_test_root} && touch made && stat -c %U made uploaded . && id -un",
        )
        assert len(set(result.output.split())) == 1

    @pytest.mark.parametrize("directory", ["/tmp", "$HOME"])
    def test_binary_file_and_awkward_path(self, sandbox_backend: SandboxBackendProtocol, directory: str) -> None:
        root = sandbox_backend.execute(f"echo {directory}").output.strip()
        path = f"""{root}/new dir/it's "quoted" $HOME é.bin"""
        content = bytes(range(256))
        assert sandbox_backend.upload_files([(path, content)])[0].error is None
        assert sandbox_backend.download_files([path])[0].content == content

    def test_file_above_the_single_request_limit(
        self, sandbox_backend: SandboxBackendProtocol, sandbox_test_root: str
    ) -> None:
        path = f"{sandbox_test_root}/large.bin"
        content = bytes(range(256)) * 4096 * 33  # The SDK streams files above 32 MiB.
        assert sandbox_backend.upload_files([(path, content)])[0].error is None
        assert sandbox_backend.download_files([path])[0].content == content

    def test_upload_errors(self, sandbox_backend: SandboxBackendProtocol, sandbox_test_root: str) -> None:
        file = f"{sandbox_test_root}/file"
        sandbox_backend.upload_files([(file, b"x")])
        responses = sandbox_backend.upload_files(
            [(sandbox_test_root, b"x"), ("/etc/langchain-luxor", b"x"), (f"{file}/child", b"x"), (file, b"y")],
        )
        errors = [response.error for response in responses]
        assert errors[:2] == ["is_directory", "permission_denied"]
        assert "not a directory" in (errors[2] or "")
        assert errors[3] is None


def test_terminated_sandbox() -> None:
    with _create(max_duration=5 * 60) as sandbox:
        sandbox.wait_ready()
        backend = LuxorSandbox(sandbox=sandbox)
        assert backend.execute("true").exit_code == 0
    with pytest.raises((SandboxError, RuntimeError)):
        backend.execute("true")
