"""本机工作区的文档 HTTP 接口。"""

import asyncio
import json
import mimetypes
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
        self._pending: set[asyncio.Task] = set()

    def _done(self, task: asyncio.Task) -> None:
        self._pending.discard(task)
        if not task.cancelled():
            task.exception()

    async def run[Result](self, fn: Callable[..., Result], *args, **kwargs) -> Result:
        task = asyncio.create_task(run_in_threadpool(fn, *args, **kwargs))
        self._pending.add(task)
        task.add_done_callback(self._done)
        return await asyncio.shield(task)

    async def drain(self) -> None:
        while self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)


def document_http_error(
    error: PipelineError | OperationalError | PoolTimeout,
) -> HTTPException:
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
    try:
        return fn(*args, **kwargs)
    except (PipelineError, OperationalError, PoolTimeout) as error:
        raise document_http_error(error) from error


async def _read_body(request: Request, limit: int) -> bytes:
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


def _download(data: bytes, media: str, filename: str) -> Response:
    disposition = "inline" if media in _INLINE else "attachment"
    return Response(
        data,
        media_type=media,
        headers={
            "Content-Disposition": f'{disposition}; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "sandbox",
        },
    )


def document_capabilities(pipeline: DocumentPipeline | None) -> dict:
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
    router = APIRouter(
        prefix="/api/documents/{tenant}/{knowledge_base}", tags=["documents"]
    )

    def scope(tenant: str, knowledge_base: str) -> Scope:
        return _call(Scope, tenant, knowledge_base)

    def enqueue(request: Request, operation: Callable, *args):
        stopped = getattr(request.app.state, "document_worker_stopped", None)
        if stopped is None or stopped.is_set():
            raise HTTPException(
                503,
                detail={
                    "code": "worker_unavailable",
                    "message": "Document worker is unavailable",
                },
            )
        return _call(operation, *args)

    @router.get("")
    async def list_documents(
        tenant: str,
        knowledge_base: str,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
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
            body.request_key,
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
            request_key,
        )

    @router.get("/search")
    async def search(
        tenant: str,
        knowledge_base: str,
        query: str,
        k: Annotated[int, Query(ge=1, le=100)] = 10,
    ):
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
        return await io.run(
            enqueue,
            request,
            pipeline.reprocess,
            scope(tenant, knowledge_base),
            document_id,
            body.overrides,
            body.request_key,
        )

    @router.post("/{document_id}/attempts/{attempt_id}/cancel")
    async def cancel(
        tenant: str, knowledge_base: str, document_id: str, attempt_id: str
    ):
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
        original = await io.run(
            _call,
            pipeline.read_original,
            scope(tenant, knowledge_base),
            document_id,
            revision,
        )
        fmt = original["format"]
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
