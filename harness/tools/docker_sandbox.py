"""在短生命周期、资源受限的 Docker 容器中运行 shell 命令。"""

import os
import selectors
import subprocess
from time import monotonic
from typing import Annotated
from uuid import uuid4

from langchain.tools import BaseTool, ToolException, tool
from pydantic import Field

from harness._internal.defaults import (
    DEFAULT_DOCKER_IMAGE as DEFAULT_IMAGE,
)
from harness._internal.defaults import (
    DEFAULT_DOCKER_MAX_OUTPUT_BYTES as DEFAULT_MAX_OUTPUT_BYTES,
)
from harness._internal.defaults import (
    DEFAULT_DOCKER_TIMEOUT_SECONDS as DEFAULT_TIMEOUT_SECONDS,
)

# docker create/rm 等管理操作的超时时间，与容器内命令的执行超时相互独立。
_MANAGEMENT_TIMEOUT_SECONDS = 10


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    """运行 docker CLI 管理命令；不因非零退出码抛异常，由调用方检查 returncode。"""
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
    """强制删除沙箱容器；容器已不存在时静默忽略。"""
    result = _docker("rm", "--force", "--volumes", container)
    if result.returncode and "no such container" not in result.stderr.lower():
        raise ToolException(
            f"Could not remove sandbox {container}: {result.stderr.strip()}"
        )


def _start(
    container: str, timeout_seconds: int, max_output_bytes: int
) -> dict[str, str | int | None]:
    """附加到容器并流式收集输出，直到命令结束、超时或达到输出上限。"""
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
        # 以剩余时间为窗口等待输出，确保不会阻塞超过截止时间。
        try:
            while (remaining := deadline - monotonic()) > 0 and selector.select(
                remaining
            ):
                # 最多多读 1 字节，用于检测输出是否超出上限。
                chunk = os.read(
                    process.stdout.fileno(),
                    min(8192, max_output_bytes - len(output) + 1),
                )
                # EOF 表示容器已退出，等待其结束并记录退出码。
                if not chunk:
                    exit_code = process.wait(timeout=max(0, deadline - monotonic()))
                    status = "completed"
                    break
                output.extend(chunk)
                # 超出上限时截断输出并标记状态。
                if len(output) > max_output_bytes:
                    del output[max_output_bytes:]
                    status = "output_limit"
                    break
        except subprocess.TimeoutExpired:
            # 达到截止时间，status 保持为 timeout。
            pass
        finally:
            # 确保附加的 docker 进程不会残留。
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
    """使用调用方指定的镜像和执行限制构建 LangChain 工具。"""
    if timeout_seconds <= 0 or max_output_bytes <= 0:
        raise ValueError("Docker sandbox timeout and output limits must be positive.")

    @tool
    def docker_run(
        command: Annotated[str, Field(min_length=1, max_length=8192)],
    ) -> dict:
        """在全新的 Docker 沙箱中运行 /bin/sh 命令，返回其状态、退出码和合并后的输出。"""
        # NUL 字符无法通过 argv 传递，空白命令也没有执行意义。
        if not command.strip() or "\0" in command:
            raise ToolException(
                "Provide a non-blank shell command without NUL characters."
            )
        container = f"harness-sandbox-{uuid4().hex}"
        try:
            try:
                # 以最小权限创建容器：禁用网络、只读根文件系统、非 root 用户、丢弃全部 capabilities，并限制 CPU、内存和进程数。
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

    # 把 ToolException 的消息作为工具结果返回给模型，而不是向调用方抛出异常。
    docker_run.handle_tool_error = True
    return docker_run
