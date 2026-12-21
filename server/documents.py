"""本机工作区的文档 HTTP 接口。"""

import asyncio
import json
import mimetypes
import re
from collections.abc import Callable
from typing import Annotated, Literal
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.concurrency import run_in_threadpool

from harness.documents import (
    DocumentPipeline,
    PipelineError,
    Scope,
    Source,
    canonical_format,
)

from .chat_messages import MAX_CHAT_ATTACHMENTS

_STATUS = {
    "not_found": 404,
    "request_conflict": 409,
    "source_too_large": 413,
    "unsupported_format": 415,
}
_INLINE = {
    "application/pdf",
    "text/plain",
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/avif",
}
JsonOverrides = dict[str, object]
# Content-Disposition 头只接受有限的文件名字符,防御头部注入与非 ASCII 编码异常。
_FILENAME_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class _Submission(BaseModel):
    kind: Literal["manual", "file_url", "web_url"]
    title: str
    request_key: str
    body: str | None = None
    url: str | None = None
    format: str | None = None
    overrides: JsonOverrides = Field(default_factory=dict)


class _Reprocess(BaseModel):
    request_key: str
    overrides: JsonOverrides = Field(default_factory=dict)


class DocumentRequests:
    """保留文档 I/O 的所有权，直到线程释放数据库资源。"""

    def __init__(self) -> None:
        """初始化空的在途任务集合。"""
        self._pending: set[asyncio.Task] = set()

    def _done(self, task: asyncio.Task) -> None:
        """在途任务完成后的回调：移出集合并取回异常，避免 asyncio 记录未取回的异常。"""
        self._pending.discard(task)
        # 取回(并丢弃)异常,避免 asyncio 记录 "exception was never retrieved";
        # 取消的任务调用 exception() 会抛 CancelledError,需先跳过。
        if not task.cancelled():
            task.exception()

    async def run[Result](self, fn: Callable[..., Result], *args, **kwargs) -> Result:
        """把文档 I/O 调度到线程池执行并返回结果。

        任务登记到在途集合以便停机时排空；await 用 shield 隔离取消，客户端断连不会
        中断线程池中的数据库操作。
        """
        task = asyncio.create_task(run_in_threadpool(fn, *args, **kwargs))
        self._pending.add(task)
        task.add_done_callback(self._done)
        # shield 隔离取消:客户端断连会取消请求协程,但线程池里的文档 I/O 必须
        # 完整跑完,否则数据库连接/事务被中途丢弃,停机时的 drain() 也等不到它收尾。
        return await asyncio.shield(task)

    async def drain(self) -> None:
        """等待所有在途任务完成，供停机时排空文档 I/O。"""
        while self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)

    def __len__(self) -> int:
        """返回在途任务数量。"""
        return len(self._pending)


def document_http_error(
    error: PipelineError | OperationalError | PoolTimeout,
) -> HTTPException:
    """把文档 pipeline 与数据库异常转换为对应的 HTTPException。

    数据库不可用与附件服务未启用统一映射为 503，其余按错误码查表，未登记的码
    兜底为 422。
    """
    if isinstance(error, (OperationalError, PoolTimeout)):
        return HTTPException(
            503,
            detail={
                "code": "database_unavailable",
                "message": "Document database is unavailable",
            },
        )
    if error.code == "attachments_unavailable":
        return HTTPException(503, detail=error.as_dict())
    return HTTPException(_STATUS.get(error.code, 422), detail=error.as_dict())


def _call(fn: Callable, *args, **kwargs):
    """执行同步文档操作，并把 pipeline 与数据库异常转换为 HTTP 错误。"""
    try:
        return fn(*args, **kwargs)
    except (PipelineError, OperationalError, PoolTimeout) as error:
        raise document_http_error(error) from error


async def _read_body(request: Request, limit: int) -> bytes:
    """按字节上限读取请求体，超限立即抛出 413。"""
    content = bytearray()
    async for part in request.stream():
        if len(content) + len(part) > limit:
            raise HTTPException(
                413,
                detail={
                    "code": "source_too_large",
                    "message": "Request exceeds the byte limit",
                },
            )
        content.extend(part)
    return bytes(content)


def _safe_filename(filename: str) -> str:
    """把下载文件名收敛到安全字符集;清洗后为空则回退通用名。"""
    return _FILENAME_UNSAFE.sub("_", filename) or "attachment"


def _download(data: bytes, media: str, filename: str) -> Response:
    """构造文档内容响应：可内联的媒体类型直接展示，其余强制下载。

    附加 nosniff 与 sandbox 的 CSP 头，防止响应内容被当作页面脚本执行。
    """
    disposition = "inline" if media in _INLINE else "attachment"
    return Response(
        data,
        media_type=media,
        headers={
            "Content-Disposition": f'{disposition}; filename="{_safe_filename(filename)}"',
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
        },
    )


def document_capabilities(pipeline: DocumentPipeline | None) -> dict:
    """返回文档能力描述；pipeline 未启用时只返回关闭标记。

    启用时按规范格式归组各解析器的名称与版本，并给出默认解析器、来源大小上限与
    聊天附件数量上限。
    """
    if pipeline is None:
        return {"enabled": False}
    formats: dict[str, list[dict[str, str]]] = {}
    for parser in pipeline.parsers.values():
        for fmt in sorted({canonical_format(name) for name in parser.formats}):
            formats.setdefault(fmt, []).append(
                {"name": parser.name, "version": parser.version}
            )
    return {
        "enabled": True,
        "formats": formats,
        "default_formats": sorted(pipeline.default_parsers),
        "max_source_bytes": pipeline.max_source_bytes,
        "max_chat_attachments": MAX_CHAT_ATTACHMENTS,
    }


def document_router(pipeline: DocumentPipeline, io: DocumentRequests) -> APIRouter:
    """构建文档 HTTP 路由，所有路径以租户与知识库为前缀。

    各端点把同步的 pipeline 调用经 io.run 调度到线程池执行；写操作先经 ensure_worker
    确认 worker 存活，pipeline 与数据库异常统一转换为对应的 HTTP 错误。
    """
    router = APIRouter(
        prefix="/api/documents/{tenant}/{knowledge_base}", tags=["documents"]
    )

    def scope(tenant: str, knowledge_base: str) -> Scope:
        """把路径参数收敛为 Scope 对象，非法取值转换为对应的 HTTP 错误。"""
        return _call(Scope, tenant, knowledge_base)

    def ensure_worker(request: Request) -> None:
        """校验文档 worker 存活，已停止时抛出 503。"""
        stopped = getattr(request.app.state, "document_worker_stopped", None)
        if stopped is None or stopped.is_set():
            raise HTTPException(
                503,
                detail={
                    "code": "worker_unavailable",
                    "message": "Document worker is unavailable",
                },
            )

    def enqueue(request: Request, operation: Callable, *args, **kwargs):
        """先确认 worker 存活，再执行写操作并转换异常。"""
        ensure_worker(request)
        return _call(operation, *args, **kwargs)

    @router.get("")
    async def list_documents(
        tenant: str,
        knowledge_base: str,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}，分页返回文档列表。

        每页多取一条判断 has_more，免去额外的 count 查询。
        """
        # 多取一条用于判断 has_more,免去额外的 count 查询;多出的那条不返回给客户端。
        rows = await io.run(
            _call,
            pipeline.list_documents,
            scope(tenant, knowledge_base),
            limit + 1,
            offset,
        )
        return {"items": rows[:limit], "has_more": len(rows) > limit}

    @router.post("", status_code=202)
    async def submit(tenant: str, knowledge_base: str, request: Request):
        """处理 POST /api/documents/{tenant}/{knowledge_base}，提交文本来源并进入解析队列。

        先检查 worker 存活，再按最坏转义膨胀估算请求体上限并完成 JSON 校验；
        提交成功返回 202，校验失败返回 422。
        """
        # 先廉价检查 worker 可用性,避免 worker 已停时仍把大请求体读进内存。
        ensure_worker(request)
        # 上限按最坏情况估算:正文经 JSON 转义(控制字符逐字节变 \uXXXX)最多
        # 膨胀 6 倍,再留 64KB 给 title/overrides 等元数据;在解析前就拒绝,
        # 避免超大请求体进入内存。
        raw = await _read_body(request, pipeline.max_source_bytes * 6 + 65536)
        try:
            body = _Submission.model_validate_json(raw)
        except ValidationError as error:
            raise HTTPException(
                422, detail=error.errors(include_context=False, include_input=False)
            ) from error
        source = Source(body.kind, body.body, body.format, body.url)
        return await io.run(
            enqueue,
            request,
            pipeline.submit,
            scope(tenant, knowledge_base),
            source,
            body.title,
            body.overrides,
            request_key=body.request_key,
        )

    @router.post("/upload", status_code=202)
    async def upload(
        tenant: str,
        knowledge_base: str,
        request: Request,
        title: str,
        format: str,
        request_key: Annotated[str, Header(alias="Idempotency-Key")],
        connector_id: str | None = None,
        external_id: str | None = None,
        overrides: str | None = None,
    ):
        """处理 POST /api/documents/{tenant}/{knowledge_base}/upload，以原始字节上传文档。

        overrides 须为 JSON 对象，否则返回 422；携带 connector_id 或 external_id 时
        按外部接入来源登记；幂等键取自 Idempotency-Key 请求头，成功返回 202。
        """
        config = None
        if overrides is not None:
            try:
                config = json.loads(overrides)
                if not isinstance(config, dict):
                    raise TypeError
            except (TypeError, ValueError) as error:
                raise HTTPException(
                    422,
                    detail={
                        "code": "invalid_config",
                        "message": "overrides must be a JSON object",
                    },
                ) from error
        ensure_worker(request)
        raw = await _read_body(request, pipeline.max_source_bytes)
        source = Source(
            "external"
            if connector_id is not None or external_id is not None
            else "upload",
            raw,
            format,
            connector_id=connector_id,
            external_id=external_id,
        )
        return await io.run(
            enqueue,
            request,
            pipeline.submit,
            scope(tenant, knowledge_base),
            source,
            title,
            config,
            request_key=request_key,
        )

    @router.get("/search")
    async def search(
        tenant: str,
        knowledge_base: str,
        query: str,
        k: Annotated[int, Query(ge=1, le=100)] = 10,
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/search，检索相关片段并附上上下文。"""
        selected = scope(tenant, knowledge_base)
        hits = await io.run(_call, pipeline.search, selected, query, k)
        context = await io.run(
            _call, pipeline.read_context, selected, (hit["chunk_id"] for hit in hits)
        )
        return {"hits": hits, **context}

    @router.get("/evidence")
    async def read_evidence(
        tenant: str, knowledge_base: str, chunk_id: str, request: Request
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/evidence，返回引用证据与原文跳转链接。

        为证据中的原文与各定位器拼出原文件端点地址，PDF 定位器追加页码锚点。
        """
        proof = await io.run(
            _call, pipeline.read_evidence, scope(tenant, knowledge_base), chunk_id
        )
        original = proof["original"]
        path = request.url_for(
            "document_original",
            tenant=quote(tenant, safe=""),
            knowledge_base=quote(knowledge_base, safe=""),
            document_id=original["document_id"],
            revision=original["source_revision"],
        ).path
        original["url"] = path
        proof["jumps"] = [
            {
                "locator": locator,
                "url": f"{path}#page={locator['page']}"
                if locator.get("type") == "pdf" and locator.get("page")
                else path,
            }
            for locator in proof["locations"]
        ] or [{"locator": None, "url": path}]
        return proof

    @router.get("/{document_id}")
    async def status(tenant: str, knowledge_base: str, document_id: str):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/{document_id}，返回文档处理状态。"""
        return await io.run(
            _call, pipeline.get_status, scope(tenant, knowledge_base), document_id
        )

    @router.post("/{document_id}/reprocess", status_code=202)
    async def reprocess(
        tenant: str,
        knowledge_base: str,
        document_id: str,
        body: _Reprocess,
        request: Request,
    ):
        """处理 POST /api/documents/{tenant}/{knowledge_base}/{document_id}/reprocess。

        以新的覆盖配置重新解析文档，成功返回 202。
        """
        return await io.run(
            enqueue,
            request,
            pipeline.reprocess,
            scope(tenant, knowledge_base),
            document_id,
            body.overrides,
            request_key=body.request_key,
        )

    @router.post("/{document_id}/attempts/{attempt_id}/cancel")
    async def cancel(
        tenant: str, knowledge_base: str, document_id: str, attempt_id: str
    ):
        """处理 POST /api/documents/{tenant}/{knowledge_base}/{document_id}/attempts/{attempt_id}/cancel。

        取消文档的一次指定解析尝试。
        """
        return await io.run(
            _call,
            pipeline.cancel,
            scope(tenant, knowledge_base),
            document_id,
            attempt_id,
        )

    @router.get("/{document_id}/generation")
    async def generation(
        tenant: str,
        knowledge_base: str,
        document_id: str,
        request: Request,
        generation: str | None = None,
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/{document_id}/generation。

        返回指定版本的正文结果并补全资产链接。
        """
        result = await io.run(
            _call,
            pipeline.read_generation,
            scope(tenant, knowledge_base),
            document_id,
            generation,
        )
        return add_asset_urls(result, request, tenant, knowledge_base, document_id)

    @router.get("/{document_id}/preview")
    async def preview(
        tenant: str,
        knowledge_base: str,
        document_id: str,
        request: Request,
        generation: str | None = None,
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/{document_id}/preview。

        返回指定版本的预览内容并补全资产链接。
        """
        result = await io.run(
            _call,
            pipeline.read_preview,
            scope(tenant, knowledge_base),
            document_id,
            generation,
        )
        return add_asset_urls(result, request, tenant, knowledge_base, document_id)

    def add_asset_urls(
        result: dict,
        request: Request,
        tenant: str,
        knowledge_base: str,
        document_id: str,
    ) -> dict:
        """为结果中的每个资产拼出 assets 端点地址，地址携带版本号查询参数。"""
        for asset in result["assets"]:
            path = request.url_for(
                "document_asset",
                tenant=quote(tenant, safe=""),
                knowledge_base=quote(knowledge_base, safe=""),
                document_id=document_id,
                asset_key=quote(asset["key"], safe=""),
            ).path
            asset["url"] = f"{path}?{urlencode({'generation': result['generation']})}"
        return result

    @router.get("/{document_id}/originals/{revision}", name="document_original")
    async def read_original(
        tenant: str, knowledge_base: str, document_id: str, revision: int
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/{document_id}/originals/{revision}。

        返回文档原始文件，按 format 推断媒体类型供内联预览或下载；md 与 txt 强制按
        text/plain 下发以保证可内联。
        """
        original = await io.run(
            _call,
            pipeline.read_original,
            scope(tenant, knowledge_base),
            document_id,
            revision,
        )
        fmt = original["format"]
        # format 不可信,后缀收敛到 ASCII 字母数字,否则回退 .bin,防响应头注入;
        # md/txt 强制按 text/plain 下发:mimetypes 给出的 text/markdown 不在
        # 内联白名单内会退化为强制下载。
        suffix = fmt if fmt.isascii() and fmt.isalnum() else "bin"
        media = (
            "text/plain"
            if suffix in {"md", "txt"}
            else mimetypes.guess_type(f"file.{suffix}")[0] or "application/octet-stream"
        )
        return _download(original["data"], media, f"document-{revision}.{suffix}")

    @router.get("/{document_id}/assets/{asset_key}", name="document_asset")
    async def read_asset(
        tenant: str,
        knowledge_base: str,
        document_id: str,
        asset_key: str,
        generation: str,
    ):
        """处理 GET /api/documents/{tenant}/{knowledge_base}/{document_id}/assets/{asset_key}。

        返回指定版本的解析产物；媒体类型不在内联白名单时回退为强制下载，并按类型
        推断文件后缀。
        """
        asset = await io.run(
            _call,
            pipeline.read_asset,
            scope(tenant, knowledge_base),
            document_id,
            generation,
            asset_key,
        )
        media = (
            asset.media_type
            if asset.media_type in _INLINE
            else "application/octet-stream"
        )
        suffix = mimetypes.guess_extension(media) or ".bin"
        return _download(asset.data, media, f"{asset.key}{suffix}")

    return router
