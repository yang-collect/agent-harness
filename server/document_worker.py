"""CLI 文档 worker 的配置、轮询和进程生命周期。"""

import asyncio
import logging
import multiprocessing
import os
import signal
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, closing, suppress
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from threading import Event
from time import monotonic

from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from harness.documents import (
    Adapters,
    DocumentPipeline,
    PipelineError,
    chat_adapters,
    oxr_parser,
    paddleocr_hybrid_parser,
    paddleocr_image_ocr,
    paddleocr_parser,
    tesseract_ocr,
)
from harness.llm import LLMConfig, create_chat_model

_LOGGER = logging.getLogger(__name__)
_STARTUP_TIMEOUT = 10
_GRACEFUL_TIMEOUT = 5
_TERMINATE_TIMEOUT = 2
_CHECK_INTERVAL = 0.05
# 子进程意外退出后的自动重启预算:连续快速退出超过上限则放弃,
# 维持"worker 停止后写接口 503"的既有对外语义;稳定运行一段时间后重新计满。
_RESTART_LIMIT = 3
_RESTART_DELAY_SECONDS = 5.0
_RESTART_RESET_SECONDS = 60.0
# 轮询节奏与数据库故障时的退避上限。
_POLL_INTERVAL_SECONDS = 0.25
_POLL_MAX_BACKOFF_SECONDS = 10.0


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
    # 配置了 OXR 地址时必须显式提供密钥;装配期缺失即失败,不回退哑值。
    oxr_api_key: str | None = field(default=None, repr=False)

    def build_pipeline(self) -> DocumentPipeline:
        """按配置装配文档处理 pipeline。

        按需启用 tesseract OCR 与模型适配器，配置了 PaddleOCR 或 OXR 地址时追加对应
        解析器；配置了 oxr_url 但密钥缺失或空白时抛出 PipelineError。
        """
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
            if not (self.oxr_api_key and self.oxr_api_key.strip()):
                raise PipelineError(
                    "invalid_config",
                    "oxr_url is set but the OXR API key is missing or blank",
                )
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
    """循环处理文档任务，直到父进程通过控制管道请求停止。

    每轮以当前间隔轮询停止信号并调用 run_once() 处理一批任务；数据库不可用时按
    指数退避拉长间隔并封顶 10 秒，恢复正常后回到基础节奏。
    """
    delay = _POLL_INTERVAL_SECONDS
    while not stopping(delay):
        try:
            has_task = pipeline.run_once()
        except (OperationalError, PoolTimeout) as error:
            _LOGGER.warning(
                "Document worker could not access its task store (%s)",
                type(error).__name__,
            )
            # 数据库不可用时指数退避,封顶 10s,避免每 0.25s 一条警告淹没真实错误。
            delay = min(delay * 2, _POLL_MAX_BACKOFF_SECONDS)
            continue
        delay = _POLL_INTERVAL_SECONDS
        if has_task:
            continue


def _terminate_worker(signum, _frame) -> None:
    """SIGTERM 处理器：抛出 SystemExit，让同步适配器有机会回收各自的子进程。"""
    # 让 subprocess.run 等同步适配器结束并回收自己的子进程。
    raise SystemExit(128 + signum)


def _run_worker(config: DocumentWorkerConfig, control: Connection) -> None:
    """文档 worker 子进程的入口。

    POSIX 下建立独立进程组并注册 SIGTERM 处理；构建 pipeline 后先经控制管道报告
    就绪，再进入任务轮询。启动或运行中的异常按是否已报告就绪，分别记录日志或回传
    异常类型名，最终以 SystemExit 结束，避免把不可序列化的异常对象传回父进程。
    """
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
    """等待 worker 子进程就绪，失败或超时抛出 RuntimeError。

    在启动时限内轮询控制管道与退出码；就绪标志为假、管道提前关闭、超过时限分别
    对应启动失败、启动期间退出与启动超时。
    """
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
    """在时限内等待 worker 进程退出，正常退出返回 True，超时返回 False。"""
    def still_running() -> bool:
        """判断 worker 是否仍在运行；POSIX 下进程对象消亡后还要确认进程组已不存在。"""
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
    """向 worker 发送 SIGTERM，force 为真时改发 SIGKILL。

    POSIX 下优先对整个进程组发信号；组不存在或不可操作时回退到进程对象的
    terminate/kill。
    """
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
    """驱动文档 worker 子进程的入口，以异步上下文形式提供停止标记。

    进入时启动子进程并等待就绪，随后由 supervise 在崩溃预算内自动重启，yield 的
    Event 用于向 HTTP 层通告 worker 已停止。退出时先置位停止标记并等待监督循环
    结束，再按优雅退出、SIGTERM、SIGKILL 三档超时收尾子进程并回收资源。
    """
    stopped = Event()
    context = multiprocessing.get_context("spawn")
    process: BaseProcess | None = None
    parent: Connection | None = None
    started_at = 0.0
    exits = 0
    shutting_down = False

    async def start_worker() -> None:
        """启动一个 worker 子进程并等待其就绪。

        先登记进程与管道再等待就绪，保证启动失败时仍能对其发信号并回收，
        避免产生孤儿进程。
        """
        nonlocal process, parent, started_at
        pipe_parent, pipe_child = context.Pipe()
        # spawn 经内部管道传输配置，子进程的命令行只包含启动器参数。
        candidate = context.Process(
            target=_run_worker, args=(config, pipe_child), name="document-worker"
        )
        candidate.start()
        pipe_child.close()
        # 先登记进程再等就绪:启动超时或失败时,退出路径才能对其发信号并回收,
        # 否则仍在启动中的子进程会脱离管理,变成孤儿并在解释器退出时卡住。
        process, parent = candidate, pipe_parent
        await _await_ready(candidate, pipe_parent)
        started_at = monotonic()

    async def supervise() -> None:
        """监视子进程退出并有限重启;预算耗尽后置位 stopped,交由 503 语义兜底。"""
        nonlocal exits, process, parent
        while not shutting_down:
            current = process
            if current is None:
                return
            if current.exitcode is None:
                await asyncio.sleep(_CHECK_INTERVAL)
                continue
            # 稳定运行足够久后重新计满,长期运行中的偶发崩溃仍可重启。
            if monotonic() - started_at >= _RESTART_RESET_SECONDS:
                exits = 0
            exits += 1
            if exits > _RESTART_LIMIT:
                _LOGGER.error(
                    "Document worker exited %d times in quick succession; "
                    "leaving it stopped",
                    exits,
                )
                stopped.set()
                return
            _LOGGER.warning(
                "Document worker exited unexpectedly; restarting (%d of %d)",
                exits,
                _RESTART_LIMIT,
            )
            await asyncio.sleep(_RESTART_DELAY_SECONDS)
            if shutting_down:
                return
            current.join()
            current.close()
            parent.close()
            try:
                await start_worker()
            except (RuntimeError, OSError) as error:
                # 启动超时或无法创建进程:按不可用处理,保持与 worker 停止一致的对外语义。
                _LOGGER.error(
                    "Document worker restart failed (%s)", type(error).__name__
                )
                stopped.set()
                return

    watcher = None
    ready = False
    try:
        await start_worker()
        ready = True
        watcher = asyncio.create_task(supervise())
        yield stopped
    finally:
        shutting_down = True
        stopped.set()
        if watcher is not None:
            # 监督循环按检查间隔感知停止标记,会立即返回。
            await watcher
        if process is not None and process.pid is not None:
            if parent is not None:
                parent.close()
            if not ready or not await _await_exit(process, _GRACEFUL_TIMEOUT):
                _signal_worker(process)
                if not await _await_exit(process, _TERMINATE_TIMEOUT):
                    _signal_worker(process, force=True)
                    await _await_exit(process, _TERMINATE_TIMEOUT)
            await asyncio.to_thread(process.join)
            process.close()
