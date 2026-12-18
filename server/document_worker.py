"""CLI 文档 worker 的配置、轮询和进程生命周期。"""

import asyncio
import logging
import multiprocessing
import os
import signal
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, closing, suppress
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from threading import Event

from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from harness.documents import Adapters, DocumentPipeline
from harness.documents.adapters import chat_adapters, tesseract_ocr
from harness.documents.ocr import (
    oxr_parser,
    paddleocr_hybrid_parser,
    paddleocr_image_ocr,
    paddleocr_parser,
)
from harness.llm import LLMConfig, create_chat_model

_LOGGER = logging.getLogger(__name__)
_STARTUP_TIMEOUT = 10
_GRACEFUL_TIMEOUT = 5
_TERMINATE_TIMEOUT = 2
_CHECK_INTERVAL = 0.05


@dataclass(frozen=True, slots=True)
class DocumentWorkerConfig:
    """只传递连接和适配器设置，由父子进程各自创建资源。"""

    dsn: str = field(repr=False)
    allowed_hosts: tuple[str, ...] = ()
    model: LLMConfig | None = field(default=None, repr=False)
    ocr_language: str | None = None
    paddleocr_url: str | None = field(default=None, repr=False)
    paddleocr_text_url: str | None = field(default=None, repr=False)
    oxr_url: str | None = field(default=None, repr=False)
    oxr_api_key: str = field(default="dummy", repr=False)

    def build_pipeline(self) -> DocumentPipeline:
        ocr = tesseract_ocr(self.ocr_language) if self.ocr_language else None
        adapters = (
            chat_adapters(create_chat_model(self.model), ocr=ocr)
            if self.model is not None
            else Adapters(ocr=ocr)
        )
        if self.paddleocr_text_url:
            adapters.ocr_lines = paddleocr_image_ocr(self.paddleocr_text_url)
        parsers = []
        if self.paddleocr_url:
            parsers.extend(
                (
                    paddleocr_parser(self.paddleocr_url),
                    paddleocr_hybrid_parser(self.paddleocr_url),
                )
            )
        if self.oxr_url:
            parsers.append(oxr_parser(self.oxr_url, api_key=self.oxr_api_key))
        return DocumentPipeline(
            self.dsn,
            adapters=adapters,
            allowed_hosts=set(self.allowed_hosts),
            parsers=parsers,
        )


def _poll_documents(
    pipeline: DocumentPipeline, stopping: Callable[[float], bool]
) -> None:
    while not stopping(0):
        try:
            if pipeline.run_once():
                continue
        except (OperationalError, PoolTimeout) as error:
            _LOGGER.warning(
                "Document worker could not access its task store (%s)",
                type(error).__name__,
            )
        stopping(0.25)


def _terminate_worker(signum, _frame) -> None:
    # 让 subprocess.run 等同步适配器结束并回收自己的子进程。
    raise SystemExit(128 + signum)


def _run_worker(config: DocumentWorkerConfig, control: Connection) -> None:
    ready = False
    with control:
        try:
            if os.name == "posix":
                os.setsid()
                signal.signal(signal.SIGTERM, _terminate_worker)
            with closing(config.build_pipeline()) as pipeline:
                control.send((True, None))
                ready = True
                # 父进程关闭连接后，poll 会在 EOF 立即返回。
                _poll_documents(pipeline, control.poll)
        except Exception as error:  # noqa: BLE001 - report child failures without private configuration
            error_type = type(error).__name__
            if ready:
                _LOGGER.error("Document worker stopped unexpectedly (%s)", error_type)
            else:
                with suppress(OSError):
                    control.send((False, error_type))
            raise SystemExit(1) from None


async def _await_ready(process: BaseProcess, control: Connection) -> None:
    try:
        async with asyncio.timeout(_STARTUP_TIMEOUT):
            while not control.poll() and process.exitcode is None:
                await asyncio.sleep(_CHECK_INTERVAL)
            ready, error_type = control.recv() if control.poll() else (False, None)
    except TimeoutError:
        raise RuntimeError("Document worker startup timed out") from None
    except EOFError:
        raise RuntimeError("Document worker exited during startup") from None
    if not ready:
        detail = f" ({error_type})" if error_type else ""
        raise RuntimeError(f"Document worker failed to start{detail}")


async def _await_exit(process: BaseProcess, timeout: float) -> bool:
    def still_running() -> bool:
        if process.is_alive():
            return True
        if os.name == "posix":
            try:
                os.killpg(process.pid, 0)
            except (ProcessLookupError, PermissionError):
                return False
            return True
        return False

    try:
        async with asyncio.timeout(timeout):
            while still_running():
                await asyncio.sleep(_CHECK_INTERVAL)
    except TimeoutError:
        return False
    return True


def _signal_worker(process: BaseProcess, *, force: bool = False) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            # 启动前可能还没有进程组。macOS 上正在退出的组也可能返回 EPERM。
            pass
        else:
            return
    if process.is_alive():
        (process.kill if force else process.terminate)()


@asynccontextmanager
async def document_worker_process(config: DocumentWorkerConfig) -> AsyncIterator[Event]:
    stopped = Event()
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    # spawn 经内部管道传输配置，子进程的命令行只包含启动器参数。
    process = context.Process(
        target=_run_worker, args=(config, child), name="document-worker"
    )

    async def watch_exit() -> None:
        await asyncio.to_thread(wait, [process.sentinel])
        stopped.set()

    watcher = None
    ready = False
    try:
        process.start()
        child.close()
        await _await_ready(process, parent)
        ready = True
        if process.exitcode is not None:
            stopped.set()
        watcher = asyncio.create_task(watch_exit())
        yield stopped
    finally:
        stopped.set()
        parent.close()
        child.close()
        if process.pid is not None:
            if not ready or not await _await_exit(process, _GRACEFUL_TIMEOUT):
                _signal_worker(process)
                if not await _await_exit(process, _TERMINATE_TIMEOUT):
                    _signal_worker(process, force=True)
                    await _await_exit(process, _TERMINATE_TIMEOUT)
            if watcher is not None:
                await watcher
            await asyncio.to_thread(process.join)
        process.close()
