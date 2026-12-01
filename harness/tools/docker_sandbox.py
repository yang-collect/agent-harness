"""Run shell commands in short-lived, resource-limited Docker containers."""

import os
import selectors
import subprocess
from time import monotonic
from typing import Annotated
from uuid import uuid4

from langchain.tools import BaseTool, ToolException, tool
from pydantic import Field

DEFAULT_IMAGE = "alpine:3.22"
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_BYTES = 16_384
_MANAGEMENT_TIMEOUT_SECONDS = 10


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        timeout=_MANAGEMENT_TIMEOUT_SECONDS,
    )


def _remove(container: str) -> None:
    result = _docker("rm", "--force", "--volumes", container)
    if result.returncode and "no such container" not in result.stderr.lower():
        raise ToolException(
            f"Could not remove sandbox {container}: {result.stderr.strip()}"
        )


def _start(
    container: str, timeout_seconds: int, max_output_bytes: int
) -> dict[str, str | int | None]:
    deadline = monotonic() + timeout_seconds
    output = bytearray()
    exit_code = None
    status = "timeout"
    with (
        subprocess.Popen(
            ["docker", "start", "--attach", container],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        assert process.stdout is not None
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            while (remaining := deadline - monotonic()) > 0 and selector.select(
                remaining
            ):
                chunk = os.read(
                    process.stdout.fileno(),
                    min(8192, max_output_bytes - len(output) + 1),
                )
                if not chunk:
                    exit_code = process.wait(timeout=max(0, deadline - monotonic()))
                    status = "completed"
                    break
                output.extend(chunk)
                if len(output) > max_output_bytes:
                    del output[max_output_bytes:]
                    status = "output_limit"
                    break
        except subprocess.TimeoutExpired:
            pass
        finally:
            if process.poll() is None:
                process.kill()

    return {
        "status": status,
        "exit_code": exit_code,
        "output": output.decode("utf-8", errors="replace"),
    }


def create_docker_run_tool(
    *,
    image: str = DEFAULT_IMAGE,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> BaseTool:
    """Build a LangChain tool with a host-selected image and execution limits."""
    if timeout_seconds <= 0 or max_output_bytes <= 0:
        raise ValueError("Docker sandbox timeout and output limits must be positive.")

    @tool
    def docker_run(
        command: Annotated[str, Field(min_length=1, max_length=8192)],
    ) -> dict:
        """Run a /bin/sh command in a fresh Docker sandbox and return its status, exit code and combined output."""
        if not command.strip() or "\0" in command:
            raise ToolException(
                "Provide a non-blank shell command without NUL characters."
            )
        container = f"harness-sandbox-{uuid4().hex}"
        try:
            try:
                created = _docker(
                    "create",
                    "--name",
                    container,
                    "--pull=never",
                    "--network=none",
                    "--read-only",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                    "--workdir",
                    "/tmp",
                    "--user",
                    "65534:65534",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--pids-limit=64",
                    "--memory=128m",
                    "--memory-swap=128m",
                    "--cpus=1",
                    "--log-driver=none",
                    "--entrypoint=/bin/sh",
                    "--",
                    image,
                    "-c",
                    command,
                )
            except subprocess.TimeoutExpired:
                _remove(container)
                raise
            if created.returncode:
                raise ToolException(
                    f"Could not create Docker sandbox: {created.stderr.strip()}"
                )
            try:
                return _start(container, timeout_seconds, max_output_bytes)
            finally:
                _remove(container)
        except FileNotFoundError as error:
            raise ToolException(
                "Docker CLI was not found. Install Docker and make it available on PATH."
            ) from error
        except subprocess.TimeoutExpired as error:
            raise ToolException(
                f"Docker did not finish managing sandbox {container} in time."
            ) from error
        except (OSError, UnicodeError) as error:
            raise ToolException(
                f"Could not use Docker for sandbox {container}: {error}"
            ) from error

    docker_run.handle_tool_error = True
    return docker_run
