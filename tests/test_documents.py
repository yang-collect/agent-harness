import asyncio
import importlib.util
import io
import json
import threading
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import getenv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy import event, select, text
from sqlalchemy.exc import DataError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.schema import DropSchema

from harness.documents import (
    Adapters,
    Asset,
    DocumentPipeline,
    Download,
    Observation,
    OcrLine,
    Parsed,
    Parser,
    PipelineError,
    Scope,
    Snapshot,
    Source,
    SourceBlock,
)
from harness.documents import ocr as document_ocr
from harness.documents.adapters import AudioSegment, audio_parser, chat_adapters
from harness.documents.chunking import Chunk, index_text, make_chunks, split
from harness.documents.config import effective_config
from harness.documents.index import PostgresIndex
from harness.documents.parsing import (
    EvidenceResolver,
    builtin_parsers,
    decode,
    normalize,
    pdf_page_kind,
)
from harness.documents.pdf_parser import _pdf_needs_ocr
from harness.documents.schema import (
    attempts,
    chunks,
    documents,
    generations,
    index_items,
    lexical_items,
    retired_index_generations,
    task_outputs,
    tasks,
)
from harness.documents.store import postgres_engine
from server.app import create_app
from server.chat_messages import ChatAttachment, chat_attachment_message
from server.document_worker import _poll_documents, document_worker_process

_CONTEXT_ENGINEERING_PDF = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "别再只卷Prompt 了，真正拉开Agent差距的是Context Engineering.pdf"
)


def postgres_pipeline(test, *, schema=None, **kwargs):
    dsn = getenv("TEST_DOCUMENTS_DSN")
    if not dsn:
        test.skipTest("Set TEST_DOCUMENTS_DSN to run PostgreSQL integration tests")
    if schema is None:
        schema = f"test_documents_{uuid4().hex}"

        def drop_schema():
            engine = postgres_engine(dsn)
            try:
                with engine.begin() as conn:
                    conn.execute(DropSchema(schema, cascade=True))
            finally:
                engine.dispose()

        test.addCleanup(drop_schema)
    pipeline = DocumentPipeline(dsn, schema=schema, **kwargs)
    test.addCleanup(pipeline.close)
    return pipeline, schema


def document_client(test, pipeline):
    """让测试按指定阶段驱动任务，同时运行 HTTP 应用的 lifespan。"""

    @asynccontextmanager
    async def idle_worker():
        yield threading.Event()

    return test.enterContext(
        TestClient(
            create_app(documents=pipeline, document_worker=idle_worker),
            base_url="http://localhost",
        )
    )


def _minimal_png() -> bytes:
    """构造 1×1 的合法 PNG,使 Office 图片资产测试不依赖任何图像库。"""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


@dataclass(frozen=True)
class LeaseWorkerFixture:
    dsn: str
    schema: str
    claim_file: Path

    def build_pipeline(self):
        return LeasingPipeline(self.dsn, schema=self.schema, claim_file=self.claim_file)


class LeasingPipeline(DocumentPipeline):
    def __init__(self, *args, claim_file, **kwargs):
        super().__init__(*args, clock=lambda: 100.0, **kwargs)
        self.claim_file = claim_file

    def run_once(self):
        lease = self.worker._claim("main")
        # 先 touch 哨兵文件供测试探测,再永久挂起:模拟 worker 进程中途死亡但
        # 租约未释放,由外部强杀进程后按宽限超时回收租约。
        self.claim_file.touch()
        if lease is not None:
            threading.Event().wait()
        return False


class ExactIndex:
    max_tokens = 10_000
    # 数据保存在进程内存中,位于数据库之外,退役清理按外部适配器处理。
    external_state = True

    def __init__(self):
        self.items = {}
        self.break_on_text = None
        self.batches = []

    def count_tokens(self, text):
        return len(text)

    def check_quota(self, scope, items):
        self.replacement_size = len(items)

    def upsert(self, items):
        self.batches.append(tuple(items))
        if self.break_on_text and any(
            self.break_on_text in item.text for item in items
        ):
            raise TimeoutError
        self.items.update((item.id, item) for item in items)

    def verify(self, ids):
        return all(item in self.items for item in ids)

    def delete(self, ids):
        for item in ids:
            self.items.pop(item, None)

    def delete_generation(self, generation):
        self.delete(
            [item.id for item in self.items.values() if item.generation == generation]
        )

    def candidates(self, scope, query):
        return [
            (item.id, 1.0)
            for item in sorted(
                self.items.values(), key=lambda item: (item.chunk_id, item.id)
            )
            if item.scope == scope and query in item.text
        ]


def unexpected_fetch(url):
    raise AssertionError(url)


class ImageOCRClientTests(unittest.TestCase):
    def test_image_ocr_http_response_and_timeout(self):
        response = {
            "lines": [
                {
                    "text": "Curation",
                    "region": [0.1, 0.2, 0.4, 0.3],
                    "confidence": 0.98,
                },
                {"text": "工具结果", "region": [0.5, 0.2, 0.9, 0.3]},
            ]
        }
        requests = []
        release = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(
                    (self.path, self.rfile.read(int(self.headers["Content-Length"])))
                )
                if self.path == "/slow":
                    release.wait(2)
                    return
                raw = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.addCleanup(release.set)
        endpoint = f"http://127.0.0.1:{server.server_port}"
        asset = Asset("figure", b"image bytes", "image/png")
        self.assertTrue(hasattr(document_ocr, "paddleocr_image_ocr"))
        adapter = document_ocr.paddleocr_image_ocr(f"{endpoint}/recognize")
        lines = adapter(asset)
        self.assertEqual([line.text for line in lines], ["Curation", "工具结果"])
        self.assertEqual(lines[0].region, (0.1, 0.2, 0.4, 0.3))
        self.assertEqual(lines[0].confidence, 0.98)
        self.assertIsNone(lines[1].confidence)
        self.assertEqual(requests[0], ("/recognize", b"image bytes"))
        response["lines"][0]["region"] = [0.4, 0.2, 0.1, 0.3]
        with self.assertRaises(PipelineError) as invalid:
            adapter(asset)
        self.assertEqual(invalid.exception.code, "ocr_invalid_result")
        response["lines"] = []
        self.assertEqual(adapter(asset), ())
        timeout = document_ocr.paddleocr_image_ocr(f"{endpoint}/slow", timeout=0.05)
        with self.assertRaises(PipelineError) as interrupted:
            timeout(asset)
        self.assertTrue(interrupted.exception.retryable)


class ChunkingTests(unittest.TestCase):
    def test_normalize_fixture_preserves_pdf_evidence(self):
        parsed = Parsed(
            "## 退款\r\n退款期限为七天。\r\n![第2页](p2.jpg)",
            (
                Asset(
                    "p2",
                    b"page",
                    "image/jpeg",
                    "scanned_page",
                    ({"type": "pdf", "page": 2},),
                    ("p2.jpg",),
                ),
            ),
            (
                SourceBlock((0, 17), {"type": "pdf", "page": 1}),
                SourceBlock((17, 31), {"type": "pdf", "page": 2}),
            ),
        )
        normalized = normalize(
            parsed, Snapshot(1, "upload", "pdf", b""), unexpected_fetch, 1024
        )
        self.assertEqual(
            normalized.markdown, "## 退款\n退款期限为七天。\n![第2页](asset://p2)"
        )
        self.assertEqual(
            [block.span for block in normalized.source_blocks], [(0, 15), (15, 33)]
        )
        evidence = EvidenceResolver(normalized).evidence((6, 15), 1)
        self.assertEqual(
            evidence,
            [
                {
                    "source_revision": 1,
                    "locator": {"type": "pdf", "page": 1},
                    "quote": "退款期限为七天。\n",
                    "partial": False,
                }
            ],
        )
        self.assertEqual(
            index_text(" 售后手册 ", ("## 退款",), "", evidence[0]["quote"]),
            "售后手册\n## 退款\n\n退款期限为七天。\n",
        )

    def test_recursive_and_auto_candidates(self):
        config = effective_config(
            {"chunking": {"strategy": "legacy", "size": 5, "overlap": 0}}
        )["chunking"]
        markdown = "甲乙丙丁。戊己庚辛。"
        chunks, _ = make_chunks(markdown, config)
        self.assertEqual([chunk.span for chunk in chunks], [(0, 5), (5, 10)])
        self.assertEqual(
            [markdown[slice(*chunk.span)] for chunk in chunks],
            ["甲乙丙丁。", "戊己庚辛。"],
        )
        for markdown, candidates in (
            ("## 甲\n## 乙\n## 丙", ["heading", "recursive"]),
            ("第一章 开始\n正文", ["heuristic", "recursive"]),
            ("只有正文。", ["recursive"]),
            ("~~~md\n## 甲\n## 乙\n## 丙\n第一章 开始\n~~~~", ["recursive"]),
        ):
            with self.subTest(markdown=markdown):
                _, trace = make_chunks(markdown, effective_config()["chunking"])
                self.assertEqual(trace[0].candidates, candidates)

    def test_rejects_single_chunk_from_heading_strategy(self):
        config = effective_config({"chunking": {"strategy": "heading"}})["chunking"]
        with patch(
            "harness.documents.chunking._heading", return_value=[Chunk((0, 1200))]
        ):
            chunks, trace = split("文" * 1200, config, 512, 80)
        self.assertEqual(trace.selected, "recursive")
        self.assertEqual(trace.rejected, {"heading": "long_document_single_chunk"})
        self.assertEqual(
            [chunk.span for chunk in chunks], [(0, 512), (512, 1024), (1024, 1200)]
        )

    def test_protected_inline_links_and_table_prefix(self):
        config = effective_config({"chunking": {"strategy": "recursive"}})["chunking"]
        protected = "`not split` [label](https://host/a(b))"
        chunks, _ = split(protected, config, 6, 3)
        bodies = [protected[slice(*chunk.span)] for chunk in chunks]
        self.assertIn("`not split`", bodies)
        self.assertIn("[label](https://host/a(b))", bodies)
        table = "| 列 |\n| --- |\n| 数据一 |\n| 数据二 |\n"
        chunks, _ = split(table, config, 15, 0)
        self.assertEqual(chunks[1].context_prefix, "| 列 |\n| --- |\n")
        self.assertEqual(chunks[-1].span[1], len(table))

    def test_link_and_image_syntax_preserves_spans(self):
        link = r"[a \] bracket](https://example.org/a(b(c)))"
        reference = "[reference][id]"
        image = '![map](<maps/a(b).png> "Floor plan")'
        markdown = f"{link} {reference} {image}"
        chunks, _ = split(markdown, effective_config()["chunking"], 6, 0)
        self.assertEqual(
            [markdown[slice(*chunk.span)] for chunk in chunks],
            [link, reference, image],
        )
        asset = Asset("map", b"png", "image/png", references=("maps/a(b).png",))
        locator = {"type": "md", "line": 1}
        normalized = normalize(
            Parsed(markdown, (asset,), (SourceBlock((0, len(markdown)), locator),)),
            Snapshot(1, "manual", "md", b""),
            unexpected_fetch,
            1024,
        )
        self.assertEqual(normalized.markdown, f"{link} {reference} ![map](asset://map)")
        self.assertEqual(normalized.assets[0].location, (locator,))

    def test_table_rewrites_preserve_row_locations(self):
        raw = "<table><tr><th>类别</th></tr><tr><td>保价</td></tr></table>"
        first, second = raw.index("<tr>"), raw.index("<tr>", 8)
        parsed = Parsed(
            raw,
            source_blocks=(
                SourceBlock((first, second), {"type": "html", "row": 1}),
                SourceBlock(
                    (second, raw.index("</table>")), {"type": "html", "row": 2}
                ),
            ),
        )
        normalized = normalize(
            parsed, Snapshot(1, "manual", "md", b""), unexpected_fetch, 1024
        )
        self.assertEqual(normalized.markdown, "| 类别 |\n| --- |\n| 保价 |\n")
        locators = EvidenceResolver(normalized).evidence(
            (0, len(normalized.markdown)), 1
        )
        self.assertEqual(
            [(entry["locator"]["row"], entry["quote"]) for entry in locators],
            [(1, "| 类别 |\n"), (2, "| 保价 |\n")],
        )
        self.assertTrue(locators[0]["partial"])

    def test_html_parser_keeps_merged_cell_tables_as_html(self):
        parser = next(p for p in builtin_parsers() if p.name == "html")
        html = (
            "<html><body><table>"
            '<tr><th colspan="2">清单</th></tr>'
            "<tr><td>甲</td><td>乙</td></tr>"
            "</table></body></html>"
        )
        parsed = parser.read(Snapshot(1, "upload", "html", html.encode()))
        self.assertIn('<th colspan="2">清单</th>', parsed.markdown)
        self.assertIn("<table>", parsed.markdown)
        self.assertTrue(
            any(block.locator.get("table") == 1 for block in parsed.source_blocks)
        )

    def test_html_parser_renders_regular_tables_as_markdown(self):
        parser = next(p for p in builtin_parsers() if p.name == "html")
        html = (
            "<html><body><table>"
            "<tr><th>A</th><th>B</th></tr>"
            "<tr><td>1</td><td>2</td></tr>"
            "</table></body></html>"
        )
        parsed = parser.read(Snapshot(1, "upload", "html", html.encode()))
        self.assertEqual("| A | B |\n| --- | --- |\n| 1 | 2 |\n\n\n", parsed.markdown)
        self.assertEqual(
            [block.locator["row"] for block in parsed.source_blocks], [1, 2]
        )

    def test_normalize_keeps_markdown_merged_cell_tables_as_html(self):
        raw = (
            '<table><tr><td colspan="2">汇总</td></tr>'
            "<tr><td>甲</td><td>乙</td></tr></table>"
        )
        normalized = normalize(
            Parsed(
                raw,
                source_blocks=(
                    SourceBlock((0, len(raw)), {"type": "md", "line": 1}),
                ),
            ),
            Snapshot(1, "manual", "md", b""),
            unexpected_fetch,
            1024,
        )
        self.assertIn('<td colspan="2">汇总</td>', normalized.markdown)
        self.assertIn("<table>", normalized.markdown)
        self.assertIn("</table>", normalized.markdown)

    def test_math_blocks_are_protected_from_rewrites(self):
        # $$..$$ 数学区间与代码区间同受保护:伪装表格与图片引用原样保留,
        # 不触发下载也不被改写,避免破坏 LaTeX 渲染。
        markdown = (
            "$$\n"
            "![公式](https://example.com/equation.png)\n"
            "| 伪装表格 |\n"
            "| --- |\n"
            "| 数据 |\n"
            "$$"
        )
        normalized = normalize(
            Parsed(markdown), Snapshot(1, "manual", "md", b""), unexpected_fetch, 1024
        )
        self.assertEqual(normalized.markdown, markdown)

    def test_normalization_leaves_code_examples_intact(self):
        markdown = (
            "~~~md\n![test](asset://unknown)\n<table><tr><td>x</td></tr></table>\n~~~\n"
            "`![example](asset://missing)`\n"
        )
        parsed = normalize(
            Parsed(markdown), Snapshot(1, "manual", "md", b""), unexpected_fetch, 1024
        )
        self.assertEqual(parsed.markdown, markdown)

    def test_pdf_thresholds(self):
        # 钉住复合判定:占比>=0.50 判扫描页;占比>=0.10 且文本不足 10 字符也判
        # 扫描页(9/10 卡字符下限);(0.09, 0) 证明占比<0.10 时零文本页不触发 OCR。
        for ratio, length, expected in (
            (0.50, 200, "scanned_page"),
            (0.10, 9, "scanned_page"),
            (0.10, 10, "text"),
            (0.09, 0, "text"),
        ):
            self.assertEqual(pdf_page_kind(ratio, length), expected)

    def test_decode_recovers_gb18030_chinese_before_cp1252_fallback(self):
        text = "采购手册：第 1 章 设备清单\n附录 A 备件与耗材"
        self.assertEqual(decode(text.encode("gb18030")), text)
        # 西文在 gb18030 严格解码下失败(E9 后跟空格不是合法字节对),回退 cp1252。
        latin = "Café menu – naïve résumé"
        self.assertEqual(decode(latin.encode("cp1252")), latin)

    def test_docx_localized_heading_styles_map_to_levels(self):
        from docx import Document
        from docx.enum.style import WD_STYLE_TYPE

        parser = next(p for p in builtin_parsers() if p.name == "office")
        document = Document()
        # 中文模板的本地化样式名("标题 1")。
        style = document.styles.add_style("标题 1", WD_STYLE_TYPE.PARAGRAPH)
        document.add_paragraph("设备清单", style=style)
        # 中文 Word 会把内置标题的样式名存为小写英文("heading 2")。
        document.styles["Heading 2"].name = "heading 2"
        document.add_paragraph("备件与耗材", style=document.styles["heading 2"])
        buffer = io.BytesIO()
        document.save(buffer)
        parsed = parser.read(Snapshot(1, "external", "docx", buffer.getvalue()))
        self.assertIn("# 设备清单", parsed.markdown)
        self.assertIn("## 备件与耗材", parsed.markdown)

    def test_generated_scanned_pages_get_a_higher_asset_limit(self):
        scanned = Parsed(
            "![Page 1](asset://page-1)",
            (Asset("page-1", b"x" * 600, "image/png", "scanned_page"),),
        )
        normalized = normalize(
            scanned, Snapshot(1, "external", "pdf", b""), unexpected_fetch, 500, 1000
        )
        self.assertEqual(normalized.assets[0].key, "page-1")
        extracted = Parsed(
            "![Fig](asset://fig-1)", (Asset("fig-1", b"x" * 600, "image/png"),)
        )
        with self.assertRaisesRegex(PipelineError, "byte limit"):
            normalize(
                extracted, Snapshot(1, "external", "pdf", b""), unexpected_fetch, 500
            )


class PipelineTests(unittest.TestCase):
    def test_document_text_normalization_preserves_offsets(self):
        original = "甲\x00é🙂"
        expected = "甲\ufffdé🙂"
        for action in ("ocr", "ocr_lines", "caption", "observe"):
            with self.subTest(action=action):
                asset = Asset(
                    "figure",
                    b"image",
                    "image/png",
                    location=({"type": "pdf", "page": 1},),
                )
                markdown = f"{original}\n\n![Figure](asset://figure)"
                pipeline = self.make_pipeline(
                    parsers=[
                        Parser(
                            "fixture",
                            "1",
                            frozenset({"pdf"}),
                            lambda _, markdown=markdown, asset=asset: Parsed(
                                markdown,
                                (asset,),
                                (
                                    SourceBlock(
                                        (0, len(original)), {"type": "pdf", "page": 1}
                                    ),
                                ),
                            ),
                        )
                    ],
                    adapters=Adapters(
                        **{
                            action: {
                                "ocr": lambda _: original,
                                "ocr_lines": lambda _: (
                                    OcrLine(original, (0.1, 0.2, 0.6, 0.4)),
                                ),
                                "caption": lambda _: original,
                                "observe": lambda _: Observation(
                                    original, "none", False
                                ),
                            }[action]
                        }
                    ),
                )
                is_ocr = action.startswith("ocr")
                doc = pipeline.submit(
                    self.scope,
                    Source("upload", action.encode(), "pdf"),
                    "",
                    {
                        "image": {
                            "policy": "smartocr" if action == "observe" else "default",
                            "ocr": is_ocr,
                            "caption": not is_ocr,
                        },
                        "enrichment": {"summary": False},
                    },
                    action,
                )["document_id"]
                self.assertTrue(pipeline.run_once("main"))
                try:
                    processed = pipeline.run_once("images")
                except DataError:
                    self.fail(
                        "An adapter result containing NUL reached a PostgreSQL text field"
                    )
                self.assertTrue(processed)
                generation = pipeline.read_generation(self.scope, doc)
                self.assertEqual(
                    generation["markdown"], markdown.replace(original, expected)
                )
                self.assertEqual(len(generation["markdown"]), len(markdown))
                kind = "image_ocr" if is_ocr else "image_caption"
                row = next(
                    (row for row in generation["chunks"] if row["kind"] == kind), None
                )
                self.assertIsNotNone(row)
                self.assertEqual(row["body"], expected)
                self.assertEqual(row["evidence"][0]["quote"], expected)
                result = generation["outputs"]["image/figure"]["actions"][
                    "ocr" if is_ocr else action
                ]["value"]
                if action == "ocr_lines":
                    result = result[0]["text"]
                elif action == "observe":
                    result = result["caption"]
                self.assertEqual(result, expected)

    def test_failed_image_recovery_does_not_block_other_tasks(self):
        pipeline = self.pipeline
        result = pipeline.submit(
            self.scope,
            Source("upload", b"image", "png"),
            "",
            {
                "tasks": {"lease_seconds": 1, "max_deliveries": 1},
                "enrichment": {"summary": False},
            },
            "bad-recovery",
        )
        self.assertTrue(pipeline.run_once("main"))
        published = pipeline.read_generation(self.scope, result["document_id"])
        lease = pipeline.worker._claim("images")
        self.assertIsNotNone(lease)
        self.tick += 2
        second = self.submit(
            "Second document", key="second", enrichment={"summary": False}
        )
        connection_error = OperationalError(None, None, ConnectionError("disconnected"))
        with (
            patch.object(
                pipeline.worker, "_recover_image", side_effect=connection_error
            ),
            self.assertRaises(OperationalError),
        ):
            pipeline.run_once("main")
        self.assertEqual(
            pipeline.get_status(self.scope, result["document_id"])["task_counts"][
                "image"
            ],
            {"running": 1},
        )

        def invalid_recovery(conn, attempt, key, generation, *args):
            conn.execute(
                task_outputs.insert().values(
                    generation=generation,
                    task_key=key,
                    value="{}",
                )
            )
            conn.execute(text("SELECT CAST('invalid' AS integer)"))

        with patch.object(
            pipeline.worker, "_recover_image", side_effect=invalid_recovery
        ):
            try:
                progressed = pipeline.run_once("main")
            except DataError:
                self.fail("Invalid image recovery blocked the next task claim")
        self.assertTrue(progressed)
        with pipeline.store.transaction(write=False) as conn:
            row = conn.execute(
                select(tasks.c.state, tasks.c.error, tasks.c.result_ref).where(
                    tasks.c.attempt_id == lease.attempt, tasks.c.key == lease.key
                )
            ).one()
        self.assertEqual(row.state, "failed")
        self.assertEqual(json.loads(row.error)["code"], "image_recovery_failed")
        self.assertIsNone(row.result_ref)
        self.assertEqual(
            pipeline.read_generation(self.scope, result["document_id"]), published
        )
        self.assertEqual(
            pipeline.get_status(self.scope, second["document_id"])["status"],
            "completed",
        )
        pipeline.close()
        reopened = self.make_pipeline()
        queued = reopened.submit(
            self.scope, Source("manual", "Third document"), "", {}, "third"
        )
        self.assertTrue(reopened.run_once("main"))
        self.assertIn(
            "Third document",
            reopened.read_generation(self.scope, queued["document_id"])["markdown"],
        )

    def test_explicit_postgres_index_uses_its_candidate_method(self):
        class CustomIndex(PostgresIndex):
            def candidates(self, scope, query):
                return super().candidates(scope, "guide")

        scope = Scope("local", "default")
        initial, schema = postgres_pipeline(self)
        initial.submit(scope, Source("manual", "Guide"), "Guide", request_key="guide")
        while initial.run_once():
            pass
        pipeline, _ = postgres_pipeline(
            self, schema=schema, index=CustomIndex(initial.store)
        )
        self.assertEqual(len(pipeline.search(scope, "absent")), 1)

    def test_enrichment_batches_model_inputs_and_retains_source_ids(self):
        class Model:
            def __init__(self, response=None):
                self.profile = {"max_input_tokens": 650}
                self.requests = []
                self.response = response

            def invoke(self, messages):
                data = json.loads(messages[1].text)
                self.requests.append(messages)
                self_budget = sum(
                    len(message.text.encode("utf-8")) for message in messages
                )
                if self_budget > 650:
                    raise AssertionError("Model input exceeds budget")
                if self.response:
                    return AIMessage(content=self.response)
                chunks = data.get("chunks", []) if isinstance(data, dict) else data
                citations = [
                    f"[chunk:{item['id']}]" if isinstance(item, dict) else item
                    for item in chunks
                ]
                return AIMessage(content=" ".join(dict.fromkeys(citations)))

        chunks = [
            {"id": "c1", "body": "长文档" * 200},
            {"id": "c2", "body": "OCR fragment"},
        ]
        model = Model()
        result = chat_adapters(model).wiki({"title": "Guide"}, chunks)
        self.assertGreater(len(model.requests), 3)
        self.assertEqual(set(result.split()), {"[chunk:c1]", "[chunk:c2]"})
        large = Model("over budget" * 200)
        with self.assertRaises(PipelineError) as error:
            chat_adapters(large).summary(chunks)
        self.assertEqual(error.exception.code, "enrichment_input_limit")
        invented = Model("A factual statement [chunk:made-up]")
        with self.assertRaises(PipelineError) as error:
            chat_adapters(invented).wiki({"title": "Guide"}, chunks[1:])
        self.assertEqual(error.exception.code, "invalid_model_output")

    def test_question_batches_preserve_chunk_ids_and_per_chunk_limit(self):
        class Model:
            def __init__(self):
                self.profile = {"max_input_tokens": 640}
                self.requests = []

            def with_structured_output(self, schema):
                self.schema = schema
                return self

            def invoke(self, messages):
                self.requests.append(messages)
                items = json.loads(messages[1].text)
                return self.schema(
                    items=[
                        {
                            "chunk": item["chunk"],
                            "questions": [
                                item["text"][0],
                                f" {item['text'][0]} ",
                                item["text"][-1],
                                "extra",
                            ],
                        }
                        for item in items
                    ]
                    + [{"chunk": len(items), "questions": ["unmapped"]}]
                )

        model = Model()
        chunks = [
            {"id": "original/中文", "body": "甲" + '\\"\n🙂' * 140 + "乙"},
            {"id": "original/english", "body": "English text"},
            {"id": "original/another", "body": "另一个块"},
        ]
        result = chat_adapters(model).questions(chunks, 2)
        self.assertGreater(len(model.requests), 1)
        transmitted = []
        for messages in model.requests:
            size = sum(len(message.text.encode("utf-8")) for message in messages) + 16
            self.assertLessEqual(size, 640 - 160)
            payload = json.loads(messages[1].text)
            self.assertEqual(
                [item["chunk"] for item in payload], list(range(len(payload)))
            )
            transmitted.extend(item["text"] for item in payload)
        self.assertEqual(
            "".join(transmitted), "".join(chunk["body"] for chunk in chunks)
        )
        self.assertEqual(list(result), [chunk["id"] for chunk in chunks])
        self.assertEqual(result["original/中文"][0], "甲")
        self.assertEqual(result["original/english"], ["E", "t"])
        self.assertEqual(result["original/another"], ["另", "块"])
        for questions in result.values():
            self.assertEqual(len(questions), 2)
            self.assertEqual(len(set(questions)), 2)

    def test_oversize_graph_input_is_rejected_before_model_call(self):
        class Model:
            def __init__(self):
                self.profile = {"max_input_tokens": 640}
                self.requests = []

            def with_structured_output(self, schema):
                self.schema = schema
                return self

            def invoke(self, messages):
                self.requests.append(messages)
                return self.schema(entities=["Entity"], relations=[])

        model = Model()
        graph = chat_adapters(model).graph
        with self.assertRaises(PipelineError) as failure:
            graph({"id": "long", "body": '中\\"\n' * 150})
        self.assertEqual(failure.exception.code, "enrichment_input_limit")
        self.assertEqual(model.requests, [])
        body = 'Entity "名字"'
        self.assertEqual(
            graph({"id": "short", "body": body}),
            {
                "entities": ["Entity"],
                "relations": [],
            },
        )
        self.assertEqual(json.loads(model.requests[0][1].text), body)

    def test_enrichment_reads_chunk_payload_in_order_with_one_query(self):
        scope = Scope("local", "default")
        observed = []
        pipeline, _ = postgres_pipeline(
            self,
            adapters=Adapters(summary=lambda chunks: observed.extend(chunks) or "Done"),
        )
        pipeline.submit(
            scope,
            Source("manual", ("first\n\n" * 20) + ("last\n\n" * 20)),
            "Guide",
            {
                "chunking": {
                    "mode": "flat",
                    "strategy": "recursive",
                    "size": 30,
                    "overlap": 0,
                }
            },
            request_key="guide",
        )
        while pipeline.run_once(stage="main"):
            pass
        queries = []

        def record(conn, cursor, statement, params, context, many):
            if (
                statement.startswith("SELECT")
                and "FROM" in statement
                and ".chunks" in statement
            ):
                queries.append(statement)

        event.listen(pipeline.store.engine, "before_cursor_execute", record)
        try:
            self.assertTrue(pipeline.run_once(stage="enrichment"))
        finally:
            event.remove(pipeline.store.engine, "before_cursor_execute", record)
        self.assertGreater(len(observed), 2)
        self.assertEqual(observed[0]["body"].split()[0], "first")
        self.assertEqual(observed[-1]["body"].split()[-1], "last")
        self.assertEqual(len(queries), 1)

    def test_parser_defaults_only_use_the_canonical_registration(self):
        first = Parser("same", "1", frozenset({"txt"}), lambda _: Parsed("first"))
        second = Parser("same", "1", frozenset({"custom"}), lambda _: Parsed("second"))
        pipeline, _ = postgres_pipeline(self, parsers=[first, second])
        scope = Scope("local", "default")
        with TestClient(
            create_app(documents=pipeline), base_url="http://localhost"
        ) as client:
            capabilities = client.get("/api/documents").json()
        self.assertNotIn("custom", capabilities["formats"])
        self.assertNotIn("custom", capabilities["default_formats"])
        result = pipeline.submit(
            scope, Source("upload", b"text", "txt"), "Text", request_key="first"
        )
        while pipeline.run_once():
            pass
        self.assertEqual(
            pipeline.read_generation(scope, result["document_id"])["markdown"].strip(),
            "first",
        )

    def test_search_queries_batch_distinct_visible_chunks(self):
        scope = Scope("local", "default")

        class CandidateStream:
            def __init__(self, iterator):
                self.iterator = iterator

            def __iter__(self):
                return self.iterator

        class ExternalIndex(ExactIndex):
            closed = False

            def candidates(self, scope, query):
                return CandidateStream(self._candidates(scope, query))

            def _candidates(self, scope, query):
                try:
                    for i in range(100):
                        yield f"absent-{i}", 2.0
                    for candidate in super().candidates(scope, query):
                        yield candidate
                        yield candidate
                    for i in range(100):
                        yield f"absent-{i}", 0.5
                finally:
                    self.closed = True

        for kind, index, expected_queries in (
            ("postgres", None, 1),
            # 候选在只读事务外一次性收集后做单次可见性映射。
            ("external", ExternalIndex(), 1),
        ):
            with self.subTest(index=kind):
                options = {"index": index} if index is not None else {}
                pipeline, _ = postgres_pipeline(self, **options)
                for i in range(5):
                    pipeline.submit(
                        scope,
                        Source("manual", f"needle {i}"),
                        f"Test {i}",
                        request_key=str(i),
                    )
                while pipeline.run_once():
                    pass
                queries = []

                def record(
                    conn, cursor, statement, params, context, many, *, queries=queries
                ):
                    if statement.startswith("SELECT") and "index_items" in statement:
                        queries.append(statement)

                event.listen(pipeline.store.engine, "before_cursor_execute", record)
                try:
                    hits = pipeline.search(scope, "needle", k=4)
                finally:
                    event.remove(pipeline.store.engine, "before_cursor_execute", record)
                self.assertEqual(len(hits), 4)
                self.assertEqual(len({hit["chunk_id"] for hit in hits}), 4)
                self.assertEqual(
                    hits, sorted(hits, key=lambda hit: (-hit["score"], hit["chunk_id"]))
                )
                self.assertEqual(len(queries), expected_queries)
                if index is not None:
                    self.assertTrue(index.closed)

    def test_image_ocr_search_returns_each_asset_position(self):
        coordinates = (0.25, 0.25, 0.75, 0.75)
        asset = Asset(
            "diagram",
            b"image",
            "image/png",
            location=(
                {
                    "type": "pdf",
                    "page": 1,
                    "region": [0.1, 0.2, 0.5, 0.6],
                    "asset_transform": [0.4, 0, 0, 0.4, 0.1, 0.2],
                },
                {"type": "pdf", "page": 2, "region": [0.2, 0.1, 0.8, 0.7]},
            ),
        )
        parser = Parser(
            "test-pdf",
            "1",
            frozenset({"pdf"}),
            lambda _: Parsed("Native prose\n\n![Figure](asset://diagram)", (asset,)),
        )
        self.pipeline = self.make_pipeline(
            parsers=[parser],
            adapters=Adapters(
                ocr=lambda _: "legacy output",
                ocr_lines=lambda _: (OcrLine("Curation", coordinates, 0.99),),
            ),
        )
        client = document_client(self, self.pipeline)
        root = f"/api/documents/{self.scope.tenant}/{self.scope.knowledge_base}"
        response = client.post(
            f"{root}/upload",
            params={
                "title": "Figure",
                "format": "pdf",
                "overrides": '{"image":{"policy":"default","caption":false},"enrichment":{"summary":false}}',
            },
            headers={"Idempotency-Key": "figure"},
            content=b"sample",
        )
        self.assertEqual(response.status_code, 202)
        doc = response.json()["document_id"]
        self.assertTrue(self.pipeline.run_once("main"))
        self.assertTrue(self.pipeline.run_once("images"))
        hits = client.get(f"{root}/search", params={"query": "Curation"}).json()["hits"]
        self.assertEqual(len(hits), 1)
        result = client.get(
            f"{root}/evidence", params={"chunk_id": hits[0]["chunk_id"]}
        ).json()
        first, second = result["jumps"]
        self.assertTrue(first["url"].endswith("#page=1"))
        self.assertTrue(second["url"].endswith("#page=2"))
        for jump in (first, second):
            self.assertEqual(jump["locator"]["asset"], "diagram")
            self.assertEqual(jump["locator"]["asset_region"], list(coordinates))
        # (0.2, 0.3, 0.4, 0.5) 为推导值:OCR 行坐标 (0.25,0.25,0.75,0.75) 经
        # asset_transform 缩放 0.4、平移 (0.1,0.2) 映射到页面后的结果。
        region = first["locator"]["region"]
        for actual, expected in zip(region, (0.2, 0.3, 0.4, 0.5), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(second["locator"]["region"], [0.2, 0.1, 0.8, 0.7])
        self.assertEqual(second["locator"]["region_kind"], "asset")
        self.assertTrue(
            all(part["quote"] == "Curation" for part in result["chunk"]["evidence"])
        )
        generation = client.get(f"{root}/{doc}/generation").json()
        self.assertEqual(client.get(generation["assets"][0]["url"]).content, b"image")
        self.assertFalse(self.pipeline.search(self.scope, "legacy"))

    def test_attachment_ocr_is_ordered_by_document_position(self):
        scope = Scope("local", "default")
        entered, release = threading.Event(), threading.Event()
        markdown = "![Page 1](asset://page-1)\n\n![Page 2](asset://page-2)"
        assets = (
            Asset(
                "page-1",
                b"first",
                "image/png",
                "scanned_page",
                ({"type": "pdf", "page": 1},),
            ),
            Asset(
                "page-2",
                b"second",
                "image/png",
                "scanned_page",
                ({"type": "pdf", "page": 2},),
            ),
            Asset("z-unplaced", b"z", "image/png"),
            Asset("a-unplaced", b"a", "image/png"),
        )
        observed = []

        def ocr(asset):
            if asset.key == "page-1":
                entered.set()
                self.assertTrue(release.wait(4))
            return f"OCR {asset.key}"

        pipeline = self.make_pipeline(
            parsers=[
                Parser(
                    "fixture",
                    "1",
                    frozenset({"pdf"}),
                    lambda _: Parsed(markdown, assets),
                )
            ],
            adapters=Adapters(
                ocr=ocr, summary=lambda chunks: observed.extend(chunks) or "summary"
            ),
        )
        options = {"image": {"policy": "default", "caption": False}}
        doc = pipeline.submit(
            scope, Source("upload", b"fixture", "pdf"), "Guide", options, "guide"
        )["document_id"]
        self.assertTrue(pipeline.run_once("main"))
        # a-unplaced 的任务键排在第一页之前。随后暂停第一页，等后续图片提交。
        self.assertTrue(pipeline.run_once("images"))
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(pipeline.run_once, "images")
            try:
                self.assertTrue(entered.wait(3))
                while pipeline.run_once("images"):
                    pass
            finally:
                release.set()
            self.assertTrue(first.result(timeout=5))
        expected = ["OCR page-1", "OCR page-2", "OCR z-unplaced", "OCR a-unplaced"]
        published = pipeline.read_generation(scope, doc)
        generation = published["generation"]
        self.assertEqual(
            [
                chunk["body"]
                for chunk in published["chunks"]
                if chunk["kind"] == "image_ocr"
            ],
            [expected[3], expected[1], expected[2], expected[0]],
        )
        self.assertTrue(pipeline.run_once("enrichment"))
        pipeline.reprocess(
            scope, doc, {"image": {"ocr": False, "caption": False}}, "reprocess"
        )
        self.assertTrue(pipeline.run_once("main"))
        self.assertNotEqual(
            pipeline.read_generation(scope, doc)["generation"], generation
        )
        self.assertEqual(
            pipeline.read_preview(scope, doc, generation)["image_ocr"],
            expected,
        )
        client = document_client(self, pipeline)
        preview = client.get(
            f"/api/documents/local/default/{doc}/preview",
            params={"generation": generation},
        )
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["image_ocr"], expected)
        self.assertEqual(
            client.get(preview.json()["assets"][0]["url"]).content, b"first"
        )
        attachment = ChatAttachment(document_id=doc, generation=generation)
        with patch(
            "server.chat_messages._CHAT_ATTACHMENT_CHARS",
            len(markdown) + 2 + len(expected[0]),
        ):
            message = chat_attachment_message(pipeline, None, [attachment])
        self.assertIn(expected[0], message.text)
        self.assertNotIn(expected[1], message.text)
        self.assertEqual([chunk["body"] for chunk in observed], expected)

    def test_read_attachment_text_limits_database_projection(self):
        pipeline = self.pipeline
        document = pipeline.submit(
            self.scope,
            Source("manual", "Initial"),
            "Historical title",
            request_key="first",
        )["document_id"]
        pipeline.run_once("main")
        generation = pipeline.get_status(self.scope, document)["active_generation"]
        pipeline.reprocess(self.scope, document, request_key="current")
        pipeline.run_once("main")
        padding = "\u2003\x1c\u00a0\n"
        markdown = "😀正文" * 20_000
        expected = markdown + "\n\n😀first\n\nsecond"
        with pipeline.store.transaction() as conn:
            conn.execute(
                generations.update()
                .where(generations.c.id == generation)
                .values(markdown=padding + markdown + padding)
            )
            # 行按 span 逆序插入(span_start 随 seq 递减),证明投影按 span 位置
            # 排序、纯空白行被裁掉,而非按插入顺序;padding 混入四种空白变体,
            # 😀 验证截断按字符而非字节计数。
            for seq, body in enumerate(("second", padding, "😀first")):
                conn.execute(
                    chunks.insert().values(
                        id=f"{generation}/ocr-{seq}",
                        generation=generation,
                        kind="image_ocr",
                        seq=seq,
                        span_start=30 - 10 * seq,
                        heading_path="[]",
                        evidence="[]",
                        body=padding + body + padding,
                        committed_at=self.tick,
                    )
                )

        queries = []

        def record(_conn, _cursor, statement, parameters, _context, _many):
            queries.append((statement, parameters))

        event.listen(pipeline.store.engine, "before_cursor_execute", record)
        try:
            result = getattr(pipeline, "read_attachment_text", None)
            self.assertIsNotNone(
                result, "Attachment reads need a bounded database interface"
            )
            read = result(self.scope, document, generation, max_chars=7)
        finally:
            event.remove(pipeline.store.engine, "before_cursor_execute", record)
        self.assertEqual(
            (read.title, read.text, read.truncated),
            ("Historical title", expected[:7], True),
        )
        with pipeline.store.transaction(write=False) as conn:
            projections = [
                conn.exec_driver_sql(statement, parameters).all()
                for statement, parameters in queries
                if statement.lstrip().startswith(("SELECT", "WITH"))
            ]
        self.assertEqual(
            projections,
            [[(generation, "Historical title")], [(expected[:8],)]],
        )
        for limit in (
            0,
            len(markdown),
            len(markdown) + 1,
            len(markdown) + 2,
            len(markdown) + 3,
            len(expected),
            len(expected) + 1,
        ):
            with self.subTest(limit=limit):
                read = pipeline.read_attachment_text(
                    self.scope, document, generation, max_chars=limit
                )
                self.assertEqual(
                    (read.title, read.text, read.truncated),
                    ("Historical title", expected[:limit], limit < len(expected)),
                )
        for scope, version in ((self.other, generation), (self.scope, "missing")):
            with self.assertRaises(PipelineError) as caught:
                pipeline.read_attachment_text(scope, document, version, max_chars=0)
            self.assertEqual(caught.exception.code, "not_found")

    def test_saved_structured_image_ocr_is_recovered_after_lease_expiry(self):
        indexed, release = threading.Event(), threading.Event()
        recognize = []
        source = Source("upload", b"image", "png")
        self.pipeline = self.make_pipeline(
            adapters=Adapters(
                ocr_lines=lambda asset: (
                    recognize.append(asset.key)
                    or OcrLine("Retained label", (0.1, 0.2, 0.6, 0.4)),
                )
            )
        )
        document = self.pipeline.submit(
            self.scope,
            source,
            "",
            {
                "image": {"policy": "default", "caption": False},
                "enrichment": {"summary": False},
                "tasks": {"lease_seconds": 1, "max_deliveries": 1},
            },
            "recover-lines",
        )["document_id"]
        self.assertTrue(self.pipeline.run_once("main"))
        original_upsert = self.index.upsert

        def delayed_upsert(items):
            indexed.set()
            release.wait(4)
            original_upsert(items)

        self.index.upsert = delayed_upsert
        worker = threading.Thread(target=self.pipeline.run_once, args=("images",))
        worker.start()
        try:
            self.assertTrue(indexed.wait(3))
            self.tick += 2
            self.assertFalse(self.make_pipeline().run_once("images"))
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(recognize, ["image-1"])
        rows = self.pipeline.read_generation(self.scope, document)["chunks"]
        recovered = next(row for row in rows if row["kind"] == "image_ocr")
        self.assertEqual(recovered["body"], "Retained label")
        self.assertEqual(
            recovered["evidence"][0]["locator"]["asset_region"], [0.1, 0.2, 0.6, 0.4]
        )
        self.assertFalse(self.pipeline.search(self.scope, "Retained label"))

    def setUp(self):
        self.schema = None
        self.index = ExactIndex()
        self.scope = Scope("tenant", "handbook")
        self.other = Scope("tenant", "elsewhere")
        self.tick = 100.0
        self.clock = lambda: self.tick
        self.pipeline = self.make_pipeline()

    def make_pipeline(self, **kwargs):
        pipeline, self.schema = postgres_pipeline(
            self, schema=self.schema, index=self.index, clock=self.clock, **kwargs
        )
        return pipeline

    def submit(self, text="初始文档", *, key="first", **overrides):
        return self.pipeline.submit(
            self.scope, Source("manual", text), "", overrides, key
        )

    def test_idempotent_submit_replays_pending_result_after_completion(self):
        result = self.submit()
        document = result["document_id"]
        self.assertEqual(result["status"], "pending")
        self.assertEqual(self.submit(), result)
        self.assertTrue(self.pipeline.run_once("main"))
        self.assertTrue(self.pipeline.run_once("enrichment"))
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["status"], "completed"
        )
        self.assertEqual(self.submit(), result)
        with self.assertRaisesRegex(PipelineError, "different request"):
            self.submit("变化")
        self.assertFalse(self.pipeline.search(self.other, "初始"))
        with self.assertRaisesRegex(PipelineError, "not found"):
            self.pipeline.get_status(self.other, document)

    def test_concurrent_uploads_share_one_document_and_task(self):
        pipelines = [self.pipeline, self.make_pipeline()]
        ready = threading.Barrier(2)

        def submit(i):
            ready.wait(3)
            return pipelines[i].submit(
                self.scope,
                Source("upload", b"same bytes", "txt"),
                "",
                request_key=f"upload-{i}",
            )

        with ThreadPoolExecutor(max_workers=2) as executor:
            first, second = executor.map(submit, range(2), timeout=5)
        self.assertEqual(first, second)
        status = self.pipeline.get_status(self.scope, first["document_id"])
        self.assertEqual(status["task_counts"], {"main": {"queued": 1}})

    def test_worker_skips_document_locked_by_another_transaction(self):
        first = self.submit("locked document", key="locked")
        self.tick += 1
        second = self.submit("available document", key="available")
        worker = self.make_pipeline()
        with self.pipeline.store.transaction() as conn:
            conn.execute(
                select(documents.c.id)
                .where(documents.c.id == first["document_id"])
                .with_for_update()
            )
            self.assertTrue(worker.run_once("main"))
            self.assertEqual(
                worker.get_status(self.scope, first["document_id"])["status"], "pending"
            )
            self.assertEqual(
                worker.get_status(self.scope, second["document_id"])["status"],
                "finalizing",
            )
        self.assertTrue(worker.run_once("main"))

    def test_replacing_generation_retires_search_entries_but_preserves_evidence(self):
        pipeline, _ = postgres_pipeline(
            self, clock=self.clock, adapters=Adapters(summary=lambda _: "Saved summary")
        )
        source = {"connector_id": "catalog", "external_id": "handbook"}
        document = pipeline.submit(
            self.scope,
            Source("external", "Copper handbook", "md", **source),
            "Old",
            request_key="old",
        )["document_id"]
        while pipeline.run_once():
            pass
        old = pipeline.read_generation(self.scope, document)
        generation = old["generation"]
        hit = pipeline.search(self.scope, "Copper")[0]
        pipeline.submit(
            self.scope,
            Source("external", "Zinc handbook", "md", **source),
            "New",
            {"tasks": {"retry_delay_seconds": []}},
            "new",
        )
        with patch.object(pipeline.index, "verify", return_value=False):
            self.assertTrue(pipeline.run_once("main"))
        self.assertEqual(pipeline.search(self.scope, "Copper"), [hit])
        self.assertFalse(pipeline.search(self.scope, "Zinc"))
        self.assertTrue(pipeline.run_once("main"))
        self.assertTrue(pipeline.search(self.scope, "Zinc"))
        self.assertFalse(pipeline.search(self.scope, "Copper"))

        peer, _ = postgres_pipeline(
            self, schema=pipeline.store.schema, clock=self.clock
        )
        with ThreadPoolExecutor(max_workers=2) as executor:
            for future in (
                executor.submit(pipeline.worker.cleanup),
                executor.submit(peer.worker.cleanup),
            ):
                future.result(timeout=5)
        with pipeline.store.transaction(write=False) as conn:
            self.assertEqual(
                conn.scalars(
                    select(index_items.c.id).where(
                        index_items.c.generation == generation
                    )
                ).all(),
                [],
            )
            self.assertIsNone(
                conn.scalar(
                    select(lexical_items.c.id).where(
                        lexical_items.c.id == hit["chunk_id"]
                    )
                )
            )
        self.assertEqual(
            pipeline.read_generation(self.scope, document, generation), old
        )
        self.assertEqual(old["outputs"]["summary"], "Saved summary")
        self.assertEqual(
            pipeline.read_evidence(self.scope, hit["chunk_id"])["chunk"]["body"],
            "Copper handbook",
        )
        self.assertEqual(
            pipeline.read_original(self.scope, document, 1)["data"], b"Copper handbook"
        )

    def test_external_index_retirement_retries_delete_and_covers_late_write(self):
        result = self.submit("Copper handbook", key="retire")
        document = result["document_id"]
        self.pipeline.run_once("main")
        retired = self.pipeline.get_status(self.scope, document)["active_generation"]
        item = next(iter(self.index.items.values()))
        self.pipeline.reprocess(self.scope, document, request_key="replace")
        self.pipeline.run_once("main")
        delete = self.index.delete_generation

        def delete_without_document_lock(generation):
            with self.pipeline.store.transaction() as conn:
                conn.execute(
                    select(documents.c.id)
                    .where(documents.c.id == document)
                    .with_for_update(nowait=True)
                )
            delete(generation)

        with patch.object(
            self.index, "delete_generation", side_effect=TimeoutError
        ) as failed:
            self.pipeline.worker.cleanup()
            failed.assert_called_once_with(retired)
        self.assertIn(item.id, self.index.items)
        self.assertNotIn(
            item.id,
            [hit["chunk_id"] for hit in self.pipeline.search(self.scope, "Copper")],
        )
        self.tick += 10
        deleting, failed = threading.Event(), threading.Event()
        peer = self.make_pipeline()

        def concurrent_delete(generation):
            if deleting.is_set():
                raise TimeoutError
            deleting.set()
            self.assertTrue(failed.wait(5))
            delete_without_document_lock(generation)

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(
                self.index, "delete_generation", side_effect=concurrent_delete
            ) as concurrent,
        ):
            successful = executor.submit(self.pipeline.worker.cleanup)
            try:
                self.assertTrue(deleting.wait(5))
                peer.worker.cleanup()
            finally:
                failed.set()
            successful.result(timeout=5)
            self.assertEqual(concurrent.call_count, 2)
        self.assertNotIn(item.id, self.index.items)
        with self.pipeline.store.transaction(write=False) as conn:
            self.assertIsNone(
                conn.scalar(select(index_items.c.id).where(index_items.c.id == item.id))
            )
        # 迟到写入:把已退役条目重新 upsert 回外部索引,验证清理仍能兜底删除。
        # +299 停在 300 秒重试间隔之内,清理应跳过(条目仍在);再 +1 跨过间隔,
        # 由 peer worker 重试删除并移除退役记录。
        self.index.upsert([item])
        with patch.object(
            self.index, "delete_generation", side_effect=delete_without_document_lock
        ) as cleaned:
            self.tick += 299
            self.pipeline.worker.cleanup()
            self.assertIn(item.id, self.index.items)
            self.tick += 1
            peer.worker.cleanup()
            self.assertNotIn(item.id, self.index.items)
            cleaned.assert_called_once_with(retired)
        self.assertEqual(
            self.pipeline.read_evidence(self.scope, item.chunk_id)["chunk"]["body"],
            "Copper handbook",
        )

    def test_retirement_uses_custom_postgres_index_adapter_when_worker_has_one(self):
        class MirroredIndex(PostgresIndex):
            external_state = True
            external = ExactIndex()

            def upsert(self, items):
                super().upsert(items)
                self.external.upsert(items)

            def delete_generation(self, generation):
                self.external.delete_generation(generation)
                super().delete_generation(generation)

        index = MirroredIndex(self.pipeline.store)
        pipeline, _ = postgres_pipeline(
            self, schema=self.schema, index=index, clock=self.clock
        )
        document = pipeline.submit(
            self.scope, Source("manual", "guide"), "Guide", request_key="old"
        )["document_id"]
        pipeline.run_once("main")
        old_item = next(iter(index.external.items.values()))
        pipeline.reprocess(self.scope, document, request_key="replacement")
        pipeline.run_once("main")

        reader, _ = postgres_pipeline(
            self, schema=self.schema, index=None, clock=self.clock
        )
        reader.worker.cleanup()
        with reader.store.transaction(write=False) as conn:
            old_mapping = conn.scalar(
                select(index_items.c.id).where(index_items.c.id == old_item.id)
            )
        pipeline.worker.cleanup()
        self.assertNotIn(old_item.id, index.external.items)
        self.assertEqual(old_mapping, old_item.id)

    def test_unreadable_task_payload_is_settled_failed_after_limited_retries(self):
        document = self.pipeline.submit(
            self.scope, Source("manual", "Guide"), "Guide", request_key="guide"
        )["document_id"]
        with self.pipeline.store.transaction(write=False) as conn:
            attempt_id = conn.scalar(
                select(documents.c.current_attempt).where(documents.c.id == document)
            )
        with self.pipeline.store.transaction() as conn:
            conn.execute(
                attempts.update()
                .where(attempts.c.id == attempt_id)
                .values(effective_config="not-json")
            )
        # 三次认领内按固定间隔重排,第三次结算为失败,队列不被坏数据卡死。
        for deliveries, state in ((1, "queued"), (2, "queued"), (3, "failed")):
            self.tick += 1
            self.pipeline.run_once()
            with self.pipeline.store.transaction(write=False) as conn:
                row = conn.execute(
                    select(tasks.c.deliveries, tasks.c.state, tasks.c.error).where(
                        tasks.c.key == "main"
                    )
                ).mappings().one()
            self.assertEqual(row["deliveries"], deliveries)
            self.assertEqual(row["state"], state)
        self.assertEqual(json.loads(row["error"])["code"], "invalid_payload")
        with self.pipeline.store.transaction(write=False) as conn:
            attempt = conn.execute(
                select(attempts.c.status, attempts.c.error).where(
                    attempts.c.id == conn.scalar(
                        select(documents.c.current_attempt).where(
                            documents.c.id == document
                        )
                    )
                )
            ).mappings().one()
        self.assertEqual(attempt["status"], "failed")
        self.assertEqual(json.loads(attempt["error"])["code"], "invalid_payload")

    def test_retired_external_index_record_is_removed_after_retention(self):
        document = self.pipeline.submit(
            self.scope, Source("manual", "Guide"), "Guide", request_key="old"
        )["document_id"]
        while self.pipeline.run_once():
            pass
        self.pipeline.reprocess(self.scope, document, request_key="replacement")
        while self.pipeline.run_once():
            pass
        retired = retired_index_generations

        def retired_rows():
            with self.pipeline.store.transaction(write=False) as conn:
                return conn.execute(
                    select(retired.c.generation, retired.c.retired_at)
                ).all()

        rows = retired_rows()
        self.assertEqual(len(rows), 1)
        # 保留期内按清理间隔重复删除,记录保留。
        self.tick = rows[0][1] + 300
        self.pipeline.worker.cleanup()
        self.assertEqual(len(retired_rows()), 1)
        # 超过 24 小时保留期后移除记录,不再为该版本产生外部删除调用。
        self.tick = rows[0][1] + 86400 + 300
        self.pipeline.worker.cleanup()
        self.assertEqual(retired_rows(), [])

    def test_postgres_search_keeps_one_active_generation_during_retirement(self):
        pipeline, _ = postgres_pipeline(self, clock=self.clock)
        source = {"connector_id": "catalog", "external_id": "concurrent"}
        document = pipeline.submit(
            self.scope,
            Source("external", "needle old", "md", **source),
            "Old",
            request_key="old",
        )["document_id"]
        pipeline.run_once("main")
        old_hits = pipeline.search(self.scope, "needle")
        search = pipeline.index.search
        snapshot_taken, published = threading.Event(), threading.Event()

        def slow_search(conn, scope, query, k):
            conn.scalar(
                select(documents.c.active_generation).where(documents.c.id == document)
            )
            snapshot_taken.set()
            self.assertTrue(published.wait(5))
            return search(conn, scope, query, k)

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(pipeline.index, "search", side_effect=slow_search),
        ):
            pending = executor.submit(pipeline.search, self.scope, "needle")
            try:
                self.assertTrue(snapshot_taken.wait(5))
                pipeline.submit(
                    self.scope,
                    Source("external", "needle new", "md", **source),
                    "New",
                    request_key="new",
                )
                self.assertTrue(pipeline.run_once("main"))
                pipeline.worker.cleanup()
            finally:
                published.set()
            self.assertEqual(pending.result(timeout=5), old_hits)
        new_hits = pipeline.search(self.scope, "needle")
        self.assertEqual(len(new_hits), 1)
        self.assertNotEqual(new_hits[0]["chunk_id"], old_hits[0]["chunk_id"])

    def test_parent_deduplication_and_offsets(self):
        result = self.submit(
            "甲乙丙丁。戊己庚辛。",
            chunking={
                "strategy": "recursive",
                "mode": "parent_child",
                "parent_size": 10,
                "child_size": 5,
                "overlap": 0,
            },
        )
        self.pipeline.run_once("main")
        saved = self.pipeline.read_generation(self.scope, result["document_id"])
        self.assertEqual(
            [(c["kind"], c["span"]) for c in saved["chunks"]],
            [
                ("parent", [0, 10]),
                ("text", [0, 5]),
                ("text", [5, 10]),
            ],
        )
        self.assertEqual(self.index.replacement_size, 2)
        hits = [self.pipeline.search(self.scope, word)[0] for word in ("甲乙", "戊己")]
        self.assertEqual(hits[0]["parent_id"], hits[1]["parent_id"])
        context = self.pipeline.read_context(
            self.scope, [hit["chunk_id"] for hit in hits]
        )
        self.assertEqual(
            len([c for c in context["context"].values() if c["kind"] == "parent"]), 1
        )
        self.assertEqual([c["span"] for c in context["chunks"]], [[0, 5], [5, 10]])

    def test_main_batch_failure_retains_previous_generation_after_restart(self):
        result = self.submit("甲乙丙丁。戊己庚辛。")
        document = result["document_id"]
        self.pipeline.run_once("main")
        original = self.pipeline.get_status(self.scope, document)["active_generation"]
        update = self.pipeline.reprocess(
            self.scope,
            document,
            {
                "chunking": {"size": 5, "overlap": 0},
                "index": {"batch_size": 1},
            },
            "reprocess",
        )
        self.index.break_on_text = "戊己"
        for delay in (5, 30, 120, 0):
            self.assertTrue(self.pipeline.run_once("main"))
            progress = self.pipeline.get_status(self.scope, document)
            self.assertTrue(progress["searchable"])
            self.assertEqual(progress["active_generation"], original)
            if delay:
                self.assertFalse(self.pipeline.run_once("main"))
            self.tick += delay
            self.pipeline = self.make_pipeline()
        self.assertEqual(progress["status"], "failed")
        self.assertEqual(progress["error"]["stage"], "indexing")
        self.assertEqual(progress["attempt_id"], update["attempt_id"])
        hit = self.pipeline.search(self.scope, "甲乙")[0]
        self.assertTrue(hit["chunk_id"].startswith(original))
        self.pipeline.worker.cleanup()
        self.assertEqual(
            {item.generation for item in self.index.items.values()}, {original}
        )

    def test_scan_tasks_publish_after_text_and_before_summary(self):
        raw = "native material\n\n![Page 2](scanned.png)"
        parsed = Parsed(
            raw,
            (
                Asset(
                    "p2",
                    b"page",
                    "image/png",
                    "scanned_page",
                    ({"type": "pdf", "page": 2},),
                    ("scanned.png",),
                ),
            ),
            (
                SourceBlock(
                    (0, 15), {"type": "pdf", "page": 1, "region": [0.1, 0.2, 0.5, 0.6]}
                ),
                SourceBlock((17, len(raw)), {"type": "pdf", "page": 2}),
            ),
        )
        self.pipeline = self.make_pipeline(
            parsers=[Parser("fixture", "1", frozenset({"pdf"}), lambda _: parsed)],
            adapters=Adapters(
                ocr=lambda _: "recognized scan",
                observe=lambda _: Observation("sample"),
                summary=lambda chunks: [c["body"] for c in chunks],
            ),
        )
        result = self.pipeline.submit(
            self.scope, Source("upload", b"%PDF-", "pdf"), "Mixed", request_key="pdf"
        )
        document = result["document_id"]
        self.pipeline.run_once("main")
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["status"], "processing"
        )
        self.assertTrue(self.pipeline.search(self.scope, "native material"))
        self.assertFalse(self.pipeline.search(self.scope, "recognized scan"))
        self.assertFalse(self.pipeline.run_once("enrichment"))
        self.pipeline.run_once("images")
        hit = self.pipeline.search(self.scope, "recognized scan")[0]
        proof = self.pipeline.read_evidence(self.scope, hit["chunk_id"])
        self.assertIsNone(proof["chunk"]["span"])
        self.assertEqual(proof["locations"], [{"type": "pdf", "page": 2}])
        self.pipeline.run_once("enrichment")
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["status"], "completed"
        )
        summary = self.pipeline.read_generation(self.scope, document)["outputs"][
            "summary"
        ]
        self.assertIn("native material", summary[0])
        self.assertEqual(summary[1], "recognized scan")

    def test_scan_placeholder_does_not_make_generation_searchable(self):
        parser = Parser(
            "scan",
            "1",
            frozenset({"pdf"}),
            lambda _: Parsed(
                "![Page 1](asset://p1)",
                (Asset("p1", b"page", "image/png", "scanned_page"),),
            ),
        )
        self.pipeline = self.make_pipeline(
            parsers=[parser], adapters=Adapters(ocr_lines=lambda _: ())
        )
        result = self.pipeline.submit(
            self.scope,
            Source("upload", b"scan", "pdf"),
            "",
            {"image": {"caption": False}},
            "scan",
        )
        document = result["document_id"]
        self.assertTrue(self.pipeline.run_once("main"))
        self.assertFalse(self.pipeline.get_status(self.scope, document)["searchable"])
        self.assertFalse(self.pipeline.search(self.scope, "Page"))
        self.assertTrue(self.pipeline.run_once("images"))
        generation = self.pipeline.read_generation(self.scope, document)
        self.assertEqual(generation["markdown"], "![Page 1](asset://p1)")
        self.assertTrue(generation["outputs"]["image/p1"]["missing_text"])
        self.assertFalse(self.pipeline.get_status(self.scope, document)["searchable"])

        self.pipeline.adapters.ocr_lines = lambda _: (
            OcrLine("Recognized sentence", (0.1, 0.1, 0.8, 0.4)),
        )
        self.pipeline.reprocess(
            self.scope, document, {"image": {"caption": False}}, "ocr"
        )
        self.assertTrue(self.pipeline.run_once("main"))
        self.assertTrue(self.pipeline.run_once("images"))
        self.assertTrue(self.pipeline.get_status(self.scope, document)["searchable"])
        self.assertTrue(self.pipeline.search(self.scope, "Recognized sentence"))
        self.assertFalse(self.pipeline.search(self.scope, "Page"))

    def test_image_failure_saves_successful_caption_once(self):
        captions, ocr = [], []

        def observe(_):
            captions.append("caption")
            return Observation("caption text", "block", False)

        def recognize(_):
            ocr.append("ocr")
            raise TimeoutError

        self.pipeline = self.make_pipeline(
            adapters=Adapters(observe=observe, ocr=recognize)
        )
        result = self.pipeline.submit(
            self.scope,
            Source("upload", b"image", "png"),
            "",
            {
                "tasks": {"max_deliveries": 2, "retry_delay_seconds": []},
            },
            "image",
        )
        document = result["document_id"]
        self.pipeline.run_once("main")
        self.pipeline.run_once("images")
        self.assertFalse(self.pipeline.search(self.scope, "caption text"))
        self.pipeline.run_once("images")
        self.assertEqual(captions, ["caption"])
        self.assertEqual(ocr, ["ocr", "ocr"])
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["task_counts"]["image"],
            {"failed": 1},
        )
        self.assertEqual(len(self.pipeline.search(self.scope, "caption text")), 1)
        output = self.pipeline.read_generation(self.scope, document)["outputs"][
            "image/image-1"
        ]
        self.assertEqual(output["actions"]["ocr"]["state"], "failed")

    def test_final_image_lease_expiry_preserves_observed_caption(self):
        entered, release = threading.Event(), threading.Event()

        def ocr(_):
            entered.set()
            release.wait(5)
            return "lost OCR"

        self.pipeline = self.make_pipeline(
            parsers=[
                Parser(
                    "fixture",
                    "1",
                    frozenset({"pdf"}),
                    lambda _: Parsed(
                        "![Page 1](asset://p1)",
                        (
                            Asset(
                                "p1",
                                b"page",
                                "image/png",
                                "scanned_page",
                                ({"type": "pdf", "page": 1},),
                            ),
                        ),
                    ),
                )
            ],
            adapters=Adapters(
                observe=lambda _: Observation("retained caption"), ocr=ocr
            ),
        )
        result = self.pipeline.submit(
            self.scope,
            Source("upload", b"fixture", "pdf"),
            "",
            {"tasks": {"lease_seconds": 1, "max_deliveries": 1}},
            "expired-ocr",
        )
        self.pipeline.run_once("main")
        worker = threading.Thread(target=self.pipeline.run_once, args=("images",))
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            self.tick += 2
            competing = self.make_pipeline()
            self.assertFalse(competing.run_once("images"))
        finally:
            release.set()
            worker.join(5)
        document = result["document_id"]
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["status"], "completed"
        )
        generation = self.pipeline.read_generation(self.scope, document)
        self.assertTrue(generation["outputs"]["image/p1"]["missing_text"])
        self.assertIn(
            "retained caption", [chunk["body"] for chunk in generation["chunks"]]
        )
        self.assertNotIn("lost OCR", [chunk["body"] for chunk in generation["chunks"]])

    def test_smartocr_decisions(self):
        for i, (observed, fallback, expected) in enumerate(
            (
                (Observation("", "none", False), True, False),
                (Observation("", "short", False), True, False),
                (Observation("", "short", True), False, True),
                (Observation("", "block", None), False, True),
                (Observation("", "none", None), True, True),
                (Observation("", "none", None), False, False),
            )
        ):
            with self.subTest(observed=observed, fallback=fallback):
                calls = []
                self.pipeline = self.make_pipeline(
                    adapters=Adapters(
                        observe=lambda _, observation=observed: observation,
                        ocr=lambda asset, calls=calls: calls.append(asset.key) or "",
                    )
                )
                self.pipeline.submit(
                    self.scope,
                    Source("upload", f"image {i}".encode(), "png"),
                    "",
                    {
                        "image": {"caption": False, "ocr_on_unobserved": fallback},
                    },
                    f"image{i}",
                )
                self.pipeline.run_once("main")
                self.pipeline.run_once("images")
                self.assertEqual(bool(calls), expected)

    def test_supersession_cancellation_and_lease_takeover(self):
        for action in ("supersede", "cancel", "takeover"):
            with self.subTest(action=action):
                entered, release = threading.Event(), threading.Event()
                reads, leases = [], []

                def parse(snapshot, reads=reads, entered=entered, release=release):
                    reads.append(snapshot.revision)
                    if len(reads) == 1:
                        entered.set()
                        release.wait(5)
                        return Parsed("stale body")
                    return Parsed("current body")

                self.pipeline = self.make_pipeline(
                    parsers=[Parser("test", "1", frozenset({"md"}), parse)]
                )
                result = self.submit(
                    key=action, tasks={"lease_seconds": 1, "retry_delay_seconds": []}
                )
                document = result["document_id"]
                execute_main = self.pipeline.worker._main

                def capture_lease(lease, leases=leases, execute_main=execute_main):
                    leases.append(lease)
                    execute_main(lease)

                def run(capture_lease=capture_lease):
                    with patch.object(self.pipeline.worker, "_main", capture_lease):
                        self.pipeline.run_once("main")

                worker = threading.Thread(target=run)
                worker.start()
                try:
                    self.assertTrue(entered.wait(3))
                    competing = self.make_pipeline(
                        parsers=self.pipeline.parsers.values()
                    )
                    if action == "supersede":
                        seen = []

                        def before_insert(
                            _conn,
                            _cursor,
                            _sql,
                            _params,
                            context,
                            _many,
                            seen=seen,
                            document=document,
                        ):
                            statement = context.compiled.statement
                            if statement.is_insert and statement.table is tasks:
                                seen.append(
                                    self.pipeline.get_status(self.scope, document)
                                )

                        event.listen(
                            competing.store.engine,
                            "before_cursor_execute",
                            before_insert,
                        )
                        try:
                            replacement = competing.reprocess(
                                self.scope, document, request_key="replacement"
                            )
                        finally:
                            event.remove(
                                competing.store.engine,
                                "before_cursor_execute",
                                before_insert,
                            )
                        self.assertEqual(len(seen), 1)
                        self.assertEqual(seen[0]["attempt_id"], result["attempt_id"])
                        self.assertEqual(
                            seen[0]["task_counts"], {"main": {"running": 1}}
                        )
                        pending = competing.get_status(self.scope, document)
                        self.assertEqual(
                            pending["attempt_id"], replacement["attempt_id"]
                        )
                        self.assertEqual(
                            pending["task_counts"], {"main": {"queued": 1}}
                        )
                        self.assertTrue(competing.run_once("main"))
                    elif action == "cancel":
                        competing.cancel(self.scope, document, result["attempt_id"])
                    else:
                        self.tick += 2
                        self.assertTrue(competing.run_once("main"))
                    stopped = Mock()
                    stopped.wait.side_effect = [False, True]
                    self.pipeline.worker._heartbeat(leases[0], stopped)
                    stopped.wait.assert_called_once()
                    self.pipeline.worker._fail(leases[0], TimeoutError())
                    if action != "takeover":
                        with self.pipeline.store.transaction(write=False) as conn:
                            old = conn.execute(
                                select(
                                    tasks.c.state, tasks.c.lease_until, tasks.c.error
                                ).where(tasks.c.attempt_id == result["attempt_id"])
                            ).one()
                        self.assertEqual(old, ("skipped", None, None))
                finally:
                    release.set()
                    worker.join(5)
                progress = self.pipeline.get_status(self.scope, document)
                if action == "cancel":
                    self.assertEqual(progress["status"], "cancelled")
                    self.assertEqual(progress["task_counts"], {"main": {"skipped": 1}})
                    self.assertIsNone(progress["active_generation"])
                else:
                    self.assertEqual(progress["status"], "finalizing")
                    self.assertTrue(self.pipeline.search(self.scope, "current body"))
                self.assertFalse(self.pipeline.search(self.scope, "stale body"))

    def test_enrichment_dedup_questions_and_failed_subtask(self):
        seen = []

        def graph(chunk):
            seen.append(chunk["idempotency_key"])
            return {"entities": ["foo"], "relations": []}

        def unavailable(*_):
            raise TimeoutError

        self.pipeline = self.make_pipeline(
            adapters=Adapters(
                graph=graph,
                summary=unavailable,
                questions=lambda chunks, k: {
                    chunks[0]["id"]: ["how does it work?", "how does it work?"]
                },
                wiki=lambda meta, _: meta["title"],
            )
        )
        result = self.submit(
            "foo",
            enrichment={"graph": True, "questions": True, "wiki": True},
            tasks={"max_deliveries": 2, "retry_delay_seconds": []},
        )
        document = result["document_id"]
        self.pipeline.run_once("main")
        while self.pipeline.run_once("enrichment"):
            pass
        self.assertEqual(len(seen), 1)
        hit = self.pipeline.search(self.scope, "how does")[0]
        self.assertEqual(
            self.pipeline.read_evidence(self.scope, hit["chunk_id"])["chunk"]["body"],
            "foo",
        )
        status = self.pipeline.get_status(self.scope, document)
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["task_counts"]["summary"], {"failed": 1})
        self.assertEqual(status["task_counts"]["graph"], {"succeeded": 1})

    def test_derived_index_batches_respect_quota(self):
        checked = []
        original_upsert = self.index.upsert

        def check_quota(scope, items):
            checked.extend(item.id for item in items)
            if any("Recognized" in item.text for item in items):
                raise PipelineError("quota_exceeded", "Index quota exceeded")

        def upsert(items):
            self.assertTrue(all(item.id in checked for item in items))
            original_upsert(items)

        self.index.check_quota = check_quota
        self.index.upsert = upsert
        self.pipeline = self.make_pipeline(
            adapters=Adapters(
                ocr_lines=lambda _: (
                    OcrLine("Recognized picture", (0.1, 0.1, 0.8, 0.4)),
                ),
                caption=lambda _: "Picture description",
                questions=lambda chunks, _: {chunks[0]["id"]: ["Contract question"]},
            )
        )
        image = self.pipeline.submit(
            self.scope,
            Source("upload", b"picture", "png"),
            "",
            {"image": {"policy": "default"}},
            "picture",
        )["document_id"]
        self.submit("Contract body", enrichment={"summary": False, "questions": True})
        while self.pipeline.run_once():
            pass

        status = self.pipeline.get_status(self.scope, image)
        self.assertEqual(status["task_errors"][0]["code"], "quota_exceeded")
        chunks = self.pipeline.read_generation(self.scope, image)["chunks"]
        self.assertTrue(
            {"Recognized picture", "Picture description"} <= {c["body"] for c in chunks}
        )
        self.assertFalse(status["searchable"])
        self.assertFalse(self.pipeline.search(self.scope, "Recognized"))
        self.assertTrue(self.pipeline.search(self.scope, "Contract question"))

    def test_stale_index_write_is_hidden_and_reclaimed(self):
        entered, release = threading.Event(), threading.Event()
        real_upsert = self.index.upsert

        def upsert(items):
            if items[0].generation.endswith("-1"):
                entered.set()
                release.wait(5)
            real_upsert(items)

        self.index.upsert = upsert
        result = self.submit(tasks={"lease_seconds": 1, "retry_delay_seconds": []})
        worker = threading.Thread(target=self.pipeline.run_once, args=("main",))
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            self.tick += 2
            competing = self.make_pipeline()
            self.assertTrue(competing.run_once("main"))
            competing.worker.cleanup()
        finally:
            release.set()
            worker.join(5)
        stale = f"{result['attempt_id']}-1"
        active = f"{result['attempt_id']}-2"
        self.assertIn(stale, {item.generation for item in self.index.items.values()})
        hits = competing.search(self.scope, "初始", k=2)
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0]["chunk_id"].startswith(active))
        self.tick += 301
        competing.worker.cleanup()
        self.assertEqual(
            {item.generation for item in self.index.items.values()}, {active}
        )

    def test_concurrent_graph_delivery_settles_once(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        def graph(chunk):
            calls.append(chunk["id"])
            entered.set()
            release.wait(5)
            return {"entities": ["记录"], "relations": []}

        self.pipeline = self.make_pipeline(adapters=Adapters(graph=graph))
        result = self.submit(enrichment={"summary": False, "graph": True})
        self.pipeline.run_once("main")
        worker = threading.Thread(target=self.pipeline.run_once, args=("enrichment",))
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            competing = self.make_pipeline(adapters=Adapters(graph=graph))
            self.assertFalse(competing.run_once("enrichment"))
        finally:
            release.set()
            worker.join(5)
        outputs = self.pipeline.read_generation(self.scope, result["document_id"])[
            "outputs"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(list(outputs), [f"graph/{calls[0]}"])

    def test_index_off_preserves_content_and_summary(self):
        self.pipeline, _ = postgres_pipeline(
            self,
            schema=self.schema,
            index=None,
            adapters=Adapters(summary=lambda _: "摘要"),
        )
        result = self.submit(index={"enabled": False})
        document = result["document_id"]
        while self.pipeline.run_once():
            pass
        progress = self.pipeline.get_status(self.scope, document)
        self.assertEqual(progress["status"], "completed")
        self.assertFalse(progress["searchable"])
        saved = self.pipeline.read_generation(self.scope, document)
        self.assertEqual(saved["chunks"][0]["body"], "初始文档")
        self.assertEqual(saved["outputs"]["summary"], "摘要")

    def test_external_revision_and_old_reference(self):
        first = self.pipeline.submit(
            self.scope,
            Source("external", "旧资料", "txt", connector_id="x", external_id="1"),
            "",
            request_key="v1",
        )
        other = self.pipeline.submit(
            self.scope,
            Source("external", "旧资料", "txt", connector_id="x", external_id="2"),
            "",
            request_key="other",
        )
        self.assertNotEqual(first["document_id"], other["document_id"])
        while self.pipeline.run_once():
            pass
        document = first["document_id"]
        old_chunk = self.pipeline.read_generation(self.scope, document)["chunks"][0][
            "id"
        ]
        second = self.pipeline.submit(
            self.scope,
            Source("external", "新资料", "txt", connector_id="x", external_id="1"),
            "",
            request_key="v2",
        )
        self.assertEqual(second["document_id"], document)
        self.pipeline.run_once("main")
        for key in ("re1", "re2"):
            self.pipeline.reprocess(self.scope, document, request_key=key)
            self.pipeline.run_once("main")
        proof = self.pipeline.read_evidence(self.scope, old_chunk)
        self.assertEqual(proof["original"]["source_revision"], 1)
        self.assertEqual(proof["chunk"]["span"], [0, 3])
        self.assertEqual(
            self.pipeline.read_original(self.scope, document, 1)["data"],
            "旧资料".encode(),
        )
        self.assertEqual(
            self.pipeline.read_generation(self.scope, document)["source_revision"], 2
        )
        self.assertNotIn(
            old_chunk,
            [hit["chunk_id"] for hit in self.pipeline.search(self.scope, "旧资料")],
        )

    def test_remote_snapshot_binding_keeps_revision_and_parser_on_retry(self):
        reads, downloads = [], []
        document = None

        def available_for_update():
            with self.pipeline.store.transaction() as conn:
                conn.execute(
                    select(documents.c.id)
                    .where(documents.c.id == document)
                    .with_for_update(nowait=True)
                )

        def fetch(url):
            available_for_update()
            downloads.append(url)
            return Download(b"# Remote body", "text/markdown")

        def parse(snapshot):
            reads.append(snapshot)
            if len(reads) == 1:
                raise TimeoutError
            return Parsed("# Remote body")

        parser = Parser("remote", "1", frozenset({"md"}), parse, default=False)
        self.pipeline = self.make_pipeline(fetch=fetch, parsers=[parser])
        document = self.pipeline.submit(
            self.scope,
            Source("manual", "Previous body"),
            "Previous title",
            request_key="local",
        )["document_id"]
        self.pipeline.run_once("main")
        previous = self.pipeline.get_status(self.scope, document)["active_generation"]
        fresh = self.pipeline.reprocess(
            self.scope,
            document,
            {
                "parser_rules": [{"format": "md", "parser": "remote"}],
                "tasks": {"retry_delay_seconds": []},
            },
            "remote",
        )
        with self.pipeline.store.transaction() as conn:
            # 手工抹掉 source_revision/resolved_parser 并注入 remote_source,模拟
            # 「远端轮次已建但快照绑定尚未落库」的残缺数据:重试必须重新解析远程源,
            # 并把同一 revision 与 parser 版本钉住,而不是当新文档重新绑定。
            conn.execute(
                attempts.update()
                .where(attempts.c.id == fresh["attempt_id"])
                .values(
                    source_revision=None,
                    resolved_parser=None,
                    remote_source=json.dumps(
                        {
                            "kind": "file_url",
                            "format": "md",
                            "url": "https://example.org/note.md",
                        }
                    ),
                )
            )
            conn.execute(
                documents.update()
                .where(documents.c.id == document)
                .values(latest_source_revision=None)
            )
        self.pipeline.run_once("main")
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["active_generation"],
            previous,
        )
        self.assertEqual(
            self.pipeline.read_generation(self.scope, document)["markdown"],
            "Previous body",
        )
        self.pipeline = self.make_pipeline(
            fetch=fetch,
            parsers=[
                Parser("remote", "2", parser.formats, lambda _: Parsed("Wrong parser")),
                parser,
            ],
        )
        upsert = self.index.upsert

        def write_index(items):
            available_for_update()
            upsert(items)

        with patch.object(self.index, "upsert", side_effect=write_index):
            self.assertTrue(self.pipeline.run_once("main"))
        self.assertEqual(downloads, ["https://example.org/note.md"])
        self.assertEqual(len(reads), 2)
        self.assertEqual(reads[0], reads[1])
        self.assertEqual(reads[0].revision, 2)
        current = self.pipeline.read_generation(self.scope, document)
        self.assertEqual(current["markdown"], "# Remote body")
        self.assertEqual(
            current["metadata"]["parser"], {"name": "remote", "version": "1"}
        )

    def test_snapshot_is_persisted_and_parser_version_is_pinned(self):
        calls = []

        def fetch(url):
            calls.append(url)
            return Download(b"<main><h1>Title</h1><p>Body</p></main>", "text/html")

        def parse(_):
            raise TimeoutError

        parser = Parser("test", "1", frozenset({"html"}), parse)
        self.pipeline = self.make_pipeline(fetch=fetch, parsers=[parser])
        result = self.pipeline.submit(
            self.scope,
            Source("web_url", url="https://example.org/path"),
            "",
            {
                "tasks": {"retry_delay_seconds": []},
            },
            "url",
        )
        document = result["document_id"]
        self.pipeline.run_once("main")
        self.assertEqual(len(calls), 1)
        self.pipeline = self.make_pipeline(
            fetch=fetch,
            parsers=[Parser("test", "2", parser.formats, lambda _: Parsed("new"))],
        )
        self.pipeline.run_once("main")
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["error"]["code"],
            "invalid_config",
        )
        self.pipeline.reprocess(
            self.scope,
            document,
            {"parser_rules": [{"format": "HTML", "parser": "html"}]},
            "try_builtin",
        )
        self.pipeline.run_once("main")
        self.assertIn(
            "# Title", self.pipeline.read_generation(self.scope, document)["markdown"]
        )
        self.assertEqual(len(calls), 1)

    def test_model_budget_splits_before_ids_and_retains_offsets(self):
        self.index.max_tokens = 4
        # 文本刻意混入 BMP 之外的码点(😀、𠀀):max_tokens=4 的切块必须落在
        # 码点边界上,quote 断言证明 𠀀 未被从中间截断。
        result = self.submit("甲😀乙丙丁𠀀戊己庚")
        self.pipeline.run_once("main")
        chunks = self.pipeline.read_generation(self.scope, result["document_id"])[
            "chunks"
        ]
        self.assertEqual([chunk["span"] for chunk in chunks], [[0, 4], [4, 8], [8, 9]])
        self.assertEqual(chunks[1]["evidence"][0]["quote"], "丁𠀀戊己")
        self.assertEqual(chunks[1]["previous_id"], chunks[0]["id"])
        self.assertTrue(all(len(item.text) <= 4 for item in self.index.items.values()))

    def test_audio_adapter_carries_timestamps(self):
        parser = audio_parser(
            "transcript",
            "1",
            {"wav"},
            lambda _: [AudioSegment("test transcript", 21, 500)],
        )
        self.pipeline = self.make_pipeline(parsers=[parser])
        result = self.pipeline.submit(
            self.scope, Source("upload", b"wave", "wav"), "", request_key="audio"
        )
        self.pipeline.run_once("main")
        block = self.pipeline.read_generation(self.scope, result["document_id"])[
            "chunks"
        ][0]
        self.assertEqual(
            block["evidence"][0]["locator"],
            {"type": "audio", "start_ms": 21, "end_ms": 500},
        )

    def test_searchability_tracks_enabled_and_upload_dedup(self):
        source = Source("upload", b"one two", ".TXT")
        first = self.pipeline.submit(self.scope, source, "", request_key="upload")
        duplicate = self.pipeline.submit(
            self.scope, source, "", request_key="duplicate"
        )
        self.assertEqual(first, duplicate)
        self.pipeline.cancel(self.scope, first["document_id"], first["attempt_id"])
        retry = self.pipeline.submit(self.scope, source, "", request_key="retry")
        self.assertEqual(first["document_id"], retry["document_id"])
        self.assertNotEqual(first["attempt_id"], retry["attempt_id"])
        self.pipeline.run_once("main")
        self.pipeline.set_enabled(self.scope, first["document_id"], False)
        self.assertFalse(
            self.pipeline.get_status(self.scope, first["document_id"])["searchable"]
        )
        self.assertFalse(self.pipeline.search(self.scope, "two"))

    def test_upload_deduplicates_source_and_reprocesses_changed_parser(self):
        parser = Parser(
            "alternative",
            "1",
            frozenset({"txt"}),
            lambda _: Parsed("Alternative body"),
            default=False,
        )
        self.pipeline = self.make_pipeline(parsers=[parser])
        source = Source("upload", b"Default body", "txt")
        first = self.pipeline.submit(self.scope, source, "", request_key="first")
        self.pipeline.run_once("main")
        overrides = {"parser_rules": [{"format": "txt", "parser": "alternative"}]}
        changed = self.pipeline.submit(
            self.scope, source, "", overrides, request_key="changed"
        )
        duplicate = self.pipeline.submit(
            self.scope, source, "", overrides, request_key="duplicate"
        )
        self.assertEqual(first["document_id"], changed["document_id"])
        self.assertNotEqual(first["attempt_id"], changed["attempt_id"])
        self.assertEqual(changed, duplicate)
        self.assertTrue(self.pipeline.search(self.scope, "Default body"))
        self.assertTrue(self.pipeline.run_once("main"))
        generation = self.pipeline.read_generation(self.scope, changed["document_id"])
        self.assertEqual(generation["source_revision"], 1)
        self.assertEqual(generation["markdown"], "Alternative body")
        self.assertTrue(self.pipeline.search(self.scope, "Alternative body"))

    def test_upload_reprocesses_when_default_parser_version_changes(self):
        source = Source("upload", b"Same bytes", "txt")
        first = self.pipeline.submit(self.scope, source, "", request_key="v1")
        self.pipeline.run_once("main")

        updated = Parser(
            "text", "2", frozenset({"txt"}), lambda _: Parsed("New output")
        )
        self.pipeline = self.make_pipeline(parsers=[updated])
        second = self.pipeline.submit(self.scope, source, "", request_key="v2")
        self.assertEqual(first["document_id"], second["document_id"])
        self.assertNotEqual(first["attempt_id"], second["attempt_id"])
        self.assertTrue(self.pipeline.run_once("main"))
        generation = self.pipeline.read_generation(self.scope, second["document_id"])
        self.assertEqual(generation["source_revision"], 1)
        self.assertEqual(
            generation["metadata"]["parser"], {"name": "text", "version": "2"}
        )


class FormatAndHTTPTests(unittest.TestCase):
    def test_document_worker_retries_transient_store_errors(self):
        class Pipeline:
            failures = iter(
                [
                    OperationalError("claim", None, RuntimeError()),
                    PoolTimeout(),
                    RuntimeError(),
                ]
            )

            def run_once(self):
                raise next(self.failures)

        with (
            self.assertLogs("server.document_worker", level="WARNING") as logs,
            self.assertRaises(RuntimeError),
        ):
            _poll_documents(Pipeline(), lambda _: False)
        self.assertEqual(len(logs.records), 2)

    def test_lease_can_be_reclaimed_after_worker_shutdown(self):
        tick = 100.0
        scope = Scope("local", "default")
        pipeline, schema = postgres_pipeline(self, clock=lambda: tick)
        options = {
            "enrichment": {"summary": False},
            "tasks": {
                "lease_seconds": 1,
                "max_deliveries": 2,
                "retry_delay_seconds": [],
            },
        }
        first = pipeline.submit(
            scope,
            Source("manual", "Published text"),
            "Guide",
            options,
            "publish",
        )
        document = first["document_id"]
        self.assertTrue(pipeline.run_once("main"))
        generation = pipeline.read_generation(scope, document)["generation"]
        retry = pipeline.reprocess(scope, document, options, request_key="retry")
        root = Path(self.enterContext(TemporaryDirectory()))
        claim_file = root / "claimed"
        config = LeaseWorkerFixture(getenv("TEST_DOCUMENTS_DSN"), schema, claim_file)

        async def abandon_claim():
            async with document_worker_process(config):
                async with asyncio.timeout(3):
                    while not claim_file.exists():
                        await asyncio.sleep(0.01)
                status = pipeline.get_status(scope, document)["task_counts"]["main"]
                self.assertEqual(status, {"running": 1})

        with patch("server.document_worker._GRACEFUL_TIMEOUT", 0.05):
            asyncio.run(abandon_claim())
        self.assertFalse(pipeline.run_once("main"))
        self.assertEqual(
            pipeline.read_generation(scope, document)["generation"], generation
        )
        tick += 2
        self.assertTrue(pipeline.run_once("main"))
        with pipeline.store.transaction(write=False) as conn:
            task = conn.execute(
                select(tasks.c.state, tasks.c.deliveries, tasks.c.lease_epoch).where(
                    tasks.c.attempt_id == retry["attempt_id"],
                    tasks.c.key == "main",
                )
            ).one()
        self.assertEqual(tuple(task), ("succeeded", 2, 2))
        self.assertEqual(
            pipeline.read_generation(scope, document, generation)["markdown"],
            "Published text",
        )

    def test_chat_passes_pinned_attachment_text_and_keeps_message_history(self):
        pipeline, _ = postgres_pipeline(self)
        scope = Scope("local", "default")
        initial = pipeline.submit(
            scope,
            Source(
                "external",
                b"First version: 17 days.",
                "txt",
                connector_id="test",
                external_id="guide",
            ),
            "Guide.txt",
            request_key="original",
        )
        while pipeline.run_once():
            pass
        document_id = initial["document_id"]
        published = pipeline.get_status(scope, document_id)["active_generation"]
        pipeline.submit(
            scope,
            Source(
                "external",
                b"Second version: 30 days.",
                "txt",
                connector_id="test",
                external_id="guide",
            ),
            "Guide.txt",
            request_key="new-version",
        )
        while pipeline.run_once():
            pass
        current = pipeline.get_status(scope, document_id)["active_generation"]
        self.assertNotEqual(current, published)
        foreign_scope = Scope("local", "other")
        foreign = pipeline.submit(
            foreign_scope,
            Source("manual", "Other scope"),
            "Private",
            request_key="foreign",
        )["document_id"]
        while pipeline.run_once():
            pass
        foreign_generation = pipeline.get_status(foreign_scope, foreign)[
            "active_generation"
        ]
        model_inputs = []

        def reply(messages):
            model_inputs.append(messages[-1].text)
            return AIMessage(content="Read the attachment.")

        attachment = {"document_id": document_id, "generation": published}
        with (
            patch("server.demo.DemoModel._reply", staticmethod(reply)),
            TestClient(
                create_app(documents=pipeline), base_url="http://localhost"
            ) as client,
        ):
            session = client.post("/api/sessions").json()["id"]
            path = f"/api/sessions/{session}"
            for invalid in (
                {"document_id": document_id, "generation": "unpublished"},
                {"document_id": foreign, "generation": foreign_generation},
            ):
                response = client.post(f"{path}/run", json={"attachments": [invalid]})
                self.assertEqual(response.status_code, 404, response.text)
            response = client.post(
                f"{path}/run",
                json={"message": "How many days?", "attachments": [attachment]},
            )
            self.assertEqual(response.status_code, 200, response.text)
            response = client.post(f"{path}/run", json={"attachments": [attachment]})
            self.assertEqual(response.status_code, 200, response.text)
            history = client.get(path).json()["messages"]
        self.assertTrue(model_inputs[0].startswith("How many days?"))
        self.assertIn("First version: 17 days.", model_inputs[0])
        self.assertNotIn("Second version: 30 days.", model_inputs[0])
        self.assertTrue(model_inputs[1].startswith("请概述附件的主要内容。"))
        self.assertEqual(
            history[0],
            {
                "role": "user",
                "text": "How many days?",
                "attachments": [{**attachment, "title": "Guide.txt"}],
            },
        )
        self.assertEqual(history[2]["text"], "")
        self.assertEqual(history[2]["attachments"], history[0]["attachments"])

    def test_document_workbench_when_disabled(self):
        client = TestClient(create_app(), base_url="http://localhost")
        home = client.get("/").text
        self.assertNotIn('href="/documents"', home)
        self.assertNotIn('href="/docs"', home)
        self.assertIn('id="attach-files" type="file" multiple', home)
        self.assertIn("/static/documents.js", client.get("/documents").text)
        self.assertEqual(client.get("/api/documents").json(), {"enabled": False})

    def test_hybrid_pdf_page_routes_at_coverage_and_text_thresholds(self):
        self.assertFalse(_pdf_needs_ocr("", 0.099))
        self.assertTrue(_pdf_needs_ocr("", 0.10))
        self.assertFalse(_pdf_needs_ocr("caption", 1))
        self.assertFalse(_pdf_needs_ocr("甲乙丙\ufffd", 0))
        self.assertTrue(_pdf_needs_ocr("甲\ufffd", 0))

    @unittest.skipUnless(
        importlib.util.find_spec("pymupdf"), "documents extra is missing"
    )
    def test_hybrid_pdf_only_joins_ocr_tables_with_matching_geometry(self):
        import pymupdf

        with pymupdf.open() as pdf:
            image = pymupdf.Pixmap(
                pymupdf.csRGB, 2, 2, bytes([220, 220, 220] * 4), False
            )
            for _ in range(4):
                page = pdf.new_page(width=300, height=400)
                page.insert_image(page.rect, pixmap=image)
            snapshot = Snapshot(1, "upload", "pdf", pdf.tobytes())
        # regions 编码续表判定:第 1 页表在页底(y1=0.95>=0.85)、第 2 页表在页顶
        # (y0=0.04<=0.15)且列域相同,应合并为一表;第 3/4 页 OCR 未返回 bbox,
        # 无几何信息一律不续表。故 4 张表合并后剩 3 个表头(count==3)。
        regions = ([0.1, 0.8, 0.9, 0.95], [0.1, 0.04, 0.9, 0.2], None, None)
        responses = [
            {
                "pages": [
                    {
                        "page": 1,
                        "blocks": [
                            {
                                "label": "table",
                                "bbox": box,
                                "content": f"<table><tr><td>Part</td><td>Value</td></tr><tr><td>P{i}</td><td>1</td></tr></table>",
                            }
                        ],
                    }
                ]
            }
            for i, box in enumerate(regions, 1)
        ]
        with patch("harness.documents.ocr._post", side_effect=responses):
            parsed = document_ocr.paddleocr_hybrid_parser(
                "http://localhost/parse"
            ).read(snapshot)
        self.assertIn("| P1 | 1 |\n| P2 | 1 |", parsed.markdown)
        self.assertEqual(parsed.markdown.count("| Part | Value |"), 3)
        last_location = parsed.source_blocks[-1].locator
        self.assertEqual(last_location["page"], 4)
        self.assertEqual(last_location["row"], 2)
        self.assertNotIn("region", last_location)

    @unittest.skipUnless(
        importlib.util.find_spec("pymupdf"), "documents extra is missing"
    )
    def test_hybrid_pdf_routes_only_deficient_pages_and_maps_regions(self):
        import pymupdf

        with pymupdf.open() as pdf:
            image = pymupdf.Pixmap(
                pymupdf.csRGB, 2, 2, bytes([220, 220, 220] * 4), False
            )
            page = pdf.new_page(width=300, height=400)
            page.insert_image(page.rect, pixmap=image)
            page.insert_text((20, 40), "Native heading")
            page = pdf.new_page(width=300, height=400)
            page.insert_text((20, 40), "def native_code():")
            pdf.new_page(width=300, height=400)
            page = pdf.new_page(width=300, height=400)
            page.insert_image(page.rect, pixmap=image)
            page.set_rotation(90)
            page = pdf.new_page(width=300, height=400)
            page.insert_image(pymupdf.Rect(0, 0, 90, 120), pixmap=image)
            page = pdf.new_page(width=300, height=400)
            page.insert_image(pymupdf.Rect(0, 0, 100, 120), pixmap=image)
            data = pdf.tobytes()
        table = "<table><tr><th>Material</th><th>North</th><th>South</th></tr><tr><td>Copper</td><td>350</td><td>410</td></tr></table>"
        blocks = [
            {
                "label": "text",
                "content": "Recognized heading",
                "bbox": [0.1, 0.1, 0.4, 0.2],
            },
            {"label": "table", "content": table, "bbox": [0.1, 0.3, 0.9, 0.5]},
            {"label": "image", "content": "", "bbox": [0.2, 0.5, 0.4, 0.7]},
            {
                "label": "table",
                "content": "<table></table>",
                "bbox": [0.1, 0.7, 0.9, 0.8],
            },
        ]
        self.assertTrue(hasattr(document_ocr, "paddleocr_hybrid_parser"))
        parser = document_ocr.paddleocr_hybrid_parser("http://localhost/parse")
        options = {
            "parser_rules": [
                {"format": "pdf", "parser": parser.name, "version": parser.version}
            ],
            "image": {"enabled": False},
            "enrichment": {"summary": False},
            "tasks": {"max_deliveries": 1},
        }
        pipeline, _ = postgres_pipeline(self, parsers=[parser])
        scope = Scope("tenant", "handbook")
        snapshot = Source("upload", data, "pdf")
        doc = pipeline.submit(scope, snapshot, "", options, request_key="hybrid")[
            "document_id"
        ]
        sizes = []

        def respond(url, raw, *_):
            self.assertTrue(url.endswith("format=png"))
            raster = pymupdf.Pixmap(raw)
            sizes.append((raster.width, raster.height))
            return {"pages": [{"page": 1, "blocks": blocks if len(sizes) == 1 else []}]}

        with patch("harness.documents.ocr._post", side_effect=respond):
            self.assertTrue(pipeline.run_once("main"))
        self.assertEqual(sizes, [(800, 600), (600, 800)])
        generation = pipeline.read_generation(scope, doc)
        self.assertEqual(
            generation["metadata"]["parser"], {"name": "pdf-hybrid", "version": "1"}
        )
        self.assertLess(
            generation["markdown"].index("Native heading"),
            generation["markdown"].index("def native_code"),
        )
        self.assertLess(
            generation["markdown"].index("def native_code"),
            generation["markdown"].index("Recognized heading"),
        )
        self.assertIn("| Copper | 350 | 410 |", generation["markdown"])
        self.assertIn("![Page 6](asset://page-6)", generation["markdown"])
        figure = next(
            asset
            for asset in generation["assets"]
            if asset["key"] == "page-4-ocr-figure-3"
        )
        crop = pipeline.read_asset(scope, doc, generation["generation"], figure["key"])
        pixmap = pymupdf.Pixmap(crop.data)
        self.assertEqual((pixmap.width, pixmap.height), (160, 120))
        self.assertEqual(pixmap.pixel(70, 50), (220, 220, 220))
        self.assertTrue(
            any("page 6" in warning for warning in generation["metadata"]["warnings"])
        )
        self.assertTrue(
            any(
                "empty table" in warning
                for warning in generation["metadata"]["warnings"]
            )
        )
        hits = pipeline.search(scope, "Copper")
        self.assertTrue(hits)
        location = next(
            loc
            for loc in pipeline.read_evidence(scope, hits[0]["chunk_id"])["locations"]
            if loc.get("row") == 2
        )
        self.assertEqual(location["page"], 4)
        self.assertEqual(location["region_kind"], "table")
        for actual, expected in zip(
            location["region"], [0.1, 0.3, 0.9, 0.5], strict=True
        ):
            self.assertAlmostEqual(actual, expected)

        pipeline.reprocess(
            scope,
            doc,
            options | {"tasks": {"max_deliveries": 2, "retry_delay_seconds": []}},
            "offline",
        )
        with patch(
            "harness.documents.ocr._post",
            side_effect=PipelineError(
                "ocr_unavailable", "Service unavailable", retryable=True
            ),
        ) as request:
            self.assertTrue(pipeline.run_once("main"))
            self.assertEqual(
                pipeline.get_status(scope, doc)["task_counts"]["main"], {"queued": 1}
            )
            self.assertTrue(pipeline.run_once("main"))
            self.assertEqual(request.call_count, 2)
        self.assertEqual(pipeline.get_status(scope, doc)["status"], "failed")
        self.assertEqual(
            pipeline.read_generation(scope, doc)["generation"], generation["generation"]
        )
        self.assertTrue(pipeline.search(scope, "Copper"))

    @unittest.skipUnless(
        importlib.util.find_spec("pymupdf"), "documents extra is missing"
    )
    def test_context_engineering_pdf_preserves_tables_and_figure_evidence(self):
        source = _CONTEXT_ENGINEERING_PDF
        if not source.is_file():
            self.skipTest("Context Engineering PDF sample is missing")
        pipeline, _ = postgres_pipeline(self)
        client = document_client(self, pipeline)
        root = "/api/documents/local/context-engineering"
        result = client.post(
            f"{root}/upload",
            params={
                "title": "Context Engineering",
                "format": "pdf",
                "overrides": '{"image":{"enabled":false},"enrichment":{"summary":false}}',
            },
            headers={"Idempotency-Key": "native-layout"},
            content=source.read_bytes(),
        )
        self.assertEqual(result.status_code, 202, result.text)
        self.assertTrue(pipeline.run_once("main"))
        document_url = f"{root}/{result.json()['document_id']}"
        status = client.get(document_url).json()
        self.assertEqual(status["status"], "completed")
        self.assertTrue(status["searchable"])
        generation = client.get(f"{document_url}/generation").json()
        self.assertEqual(
            generation["metadata"]["parser"], {"name": "pdf", "version": "2"}
        )
        data = source.read_bytes()
        snapshot = Snapshot(1, "upload", "pdf", data)
        hybrid = document_ocr.paddleocr_hybrid_parser("http://localhost/parse")
        with patch("harness.documents.ocr._post") as request:
            parsed = hybrid.read(snapshot)
            request.assert_not_called()
        self.assertEqual(parsed.markdown, generation["markdown"])
        self.assertEqual(len(parsed.assets), 8)
        pages_by_table = {}
        for block in parsed.source_blocks:
            if "table" in block.locator:
                pages_by_table.setdefault(block.locator["table"], set()).add(
                    block.locator["page"]
                )
        self.assertEqual(
            [number for number, pages in pages_by_table.items() if len(pages) > 1],
            [3, 5, 9, 10, 24],
        )
        hits = client.get(
            f"{root}/search", params={"query": "class ContextWindow", "k": 30}
        ).json()
        self.assertTrue(
            any(
                "ContextWindow" in item["body"]
                and any(part["locator"]["page"] == 22 for part in item["evidence"])
                for item in hits["chunks"]
            )
        )
        locators = [
            evidence["locator"]
            for chunk in generation["chunks"]
            for evidence in chunk["evidence"]
        ]
        self.assertEqual({loc["page"] for loc in locators}, set(range(1, 30)))
        self.assertEqual(
            {loc["table"] for loc in locators if "table" in loc}, set(range(1, 25))
        )
        self.assertEqual(len(generation["assets"]), 8)
        self.assertEqual({asset["kind"] for asset in generation["assets"]}, {"image"})
        rows = (
            ("| 中间位置 | ≈35%～45% | “中间困境”，低召回 |", 7, 6, 3, "中间困境"),
            (
                "| 外接硬盘 / 云存储 | 向量数据库 / 文件系统 / API / 工具 |",
                5,
                3,
                5,
                "外接硬盘",
            ),
            (
                "| 复杂研究报告生成 | 必须 | 多路信息融合，需要 Sub-Agent 架构 |",
                27,
                24,
                6,
                "复杂研究报告生成",
            ),
        )
        markdown = generation["markdown"]
        self.assertIn(
            "| Prompt Engineering | 2020—2022 | 如何写好输入，让 LLM 输出更好 |",
            markdown,
        )
        self.assertIn(
            "| ⑦ Structured Output | 模型回复格式的定义，例如 JSON 对象 |", markdown
        )
        self.assertEqual(
            markdown.count("| 记忆类型 | 认知科学含义 | 存储什么 | 工程实现 |"), 1
        )
        for line, page, table, row, query in rows:
            with self.subTest(table=table, row=row):
                self.assertIn(line, markdown)
                found = client.get(f"{root}/search", params={"query": query, "k": 30})
                self.assertEqual(found.status_code, 200, found.text)
                for chunk in found.json()["chunks"]:
                    if line not in chunk["body"]:
                        continue
                    evidence = client.get(
                        f"{root}/evidence", params={"chunk_id": chunk["id"]}
                    )
                    self.assertTrue(
                        any(
                            jump["url"].endswith(f"#page={page}")
                            and jump["locator"].get("table") == table
                            and jump["locator"].get("row") == row
                            and len(jump["locator"]["region"]) == 4
                            for jump in evidence.json()["jumps"]
                        )
                    )
                    break
                else:
                    self.fail(f"Missing searchable table row {table}/{row}")
        captions = {}
        for chunk in generation["chunks"]:
            for evidence in chunk["evidence"]:
                quote, loc = evidence["quote"], evidence["locator"]
                if quote.startswith(("图 1　", "图 2　", "图 3　", "图 4　")):
                    captions[loc["page"]] = loc["asset"]
        self.assertEqual(set(captions), {4, 6, 7, 11})
        for page, key in captions.items():
            asset = next(asset for asset in generation["assets"] if asset["key"] == key)
            self.assertEqual(asset["locations"][0]["page"], page)
            response = client.get(asset["url"])
            self.assertEqual(response.status_code, 200)
            self.assertEqual("figure-" + sha256(response.content).hexdigest(), key)

    @unittest.skipUnless(getenv("TEST_PADDLEOCR_URL"), "PaddleOCR service is missing")
    def test_live_hybrid_pdf_preserves_scan_table_and_indexes_figure_labels(self):
        from deploy.documents.ocr.smoke import scanned_report

        if not _CONTEXT_ENGINEERING_PDF.is_file():
            self.skipTest("Context Engineering PDF sample is missing")
        endpoint = getenv("TEST_PADDLEOCR_URL").rstrip("/")
        pipeline, _ = postgres_pipeline(
            self,
            parsers=[document_ocr.paddleocr_hybrid_parser(f"{endpoint}/parse")],
            adapters=Adapters(
                ocr_lines=document_ocr.paddleocr_image_ocr(f"{endpoint}/recognize")
            ),
        )
        client = document_client(self, pipeline)
        root = "/api/documents/local/hybrid-ocr"
        scope = Scope("local", "hybrid-ocr")
        options = {
            "parser_rules": [{"format": "pdf", "parser": "pdf-hybrid", "version": "1"}],
            "image": {"enabled": False},
            "enrichment": {"summary": False},
        }

        def upload(content, key, overrides):
            response = client.post(
                f"{root}/upload",
                params={
                    "title": "",
                    "format": "pdf",
                    "overrides": json.dumps(overrides),
                },
                headers={"Idempotency-Key": key},
                content=content,
            )
            self.assertEqual(response.status_code, 202, response.text)
            return response.json()["document_id"]

        scan = upload(scanned_report(), "scan", options)
        self.assertTrue(pipeline.run_once("main"))
        self.assertTrue(pipeline.get_status(scope, scan)["searchable"])
        rows = pipeline.read_generation(scope, scan)["markdown"].splitlines()
        self.assertIn("| Material | North | South |", rows)
        self.assertIn("| Copper | 350 | 410 |", rows)
        response = client.get(f"{root}/search", params={"query": "Copper"}).json()
        jumps = client.get(
            f"{root}/evidence", params={"chunk_id": response["hits"][0]["chunk_id"]}
        ).json()["jumps"]
        self.assertTrue(
            any(
                jump["url"].endswith("#page=1")
                and jump["locator"].get("row") == 3
                and jump["locator"].get("region_kind") == "table"
                for jump in jumps
            )
        )

        pdf = upload(
            _CONTEXT_ENGINEERING_PDF.read_bytes(),
            "context-engineering",
            options | {"image": {"policy": "default", "caption": False}},
        )
        while pipeline.run_once():
            pass
        status = pipeline.get_status(scope, pdf)
        self.assertEqual(status["status"], "completed", status)
        self.assertFalse(status["task_errors"], status)
        for phrase, expected_page in (
            ("Curation", 4),
            ("20 Total Retrieved Documents", 6),
            ("Just right", 11),
        ):
            with self.subTest(phrase=phrase):
                hits = client.get(
                    f"{root}/search", params={"query": phrase, "k": 100}
                ).json()
                for hit in hits["chunks"]:
                    if hit["kind"] != "image_ocr":
                        continue
                    proof = client.get(
                        f"{root}/evidence", params={"chunk_id": hit["id"]}
                    ).json()
                    if any(
                        part["quote"] == phrase
                        and part["locator"].get("page") == expected_page
                        and part["locator"].get("asset_region")
                        and part["locator"].get("region_kind") == "ocr_line"
                        for part in proof["chunk"]["evidence"]
                    ):
                        self.assertIn(phrase, hit["body"])
                        break
                else:
                    self.fail(
                        f"Missing figure label {phrase!r} on page {expected_page}"
                    )

    @unittest.skipUnless(
        importlib.util.find_spec("pymupdf"), "documents extra is missing"
    )
    def test_pdf_preserves_native_text_over_full_page_image(self):
        import pymupdf

        with pymupdf.open() as document:
            page = document.new_page(width=300, height=300)
            background = pymupdf.Pixmap(
                pymupdf.csRGB, 2, 2, bytes([220, 220, 220] * 4), False
            )
            page.insert_image(page.rect, pixmap=background)
            page.insert_text((15, 40), "Native invoice terms")
            data = document.tobytes()

        pipeline, _ = postgres_pipeline(self)
        scope = Scope("tenant", "handbook")
        pipeline.submit(
            scope,
            Source("upload", data, "pdf"),
            "",
            {"image": {"enabled": False}},
            "pdf",
        )
        self.assertTrue(pipeline.run_once("main"))
        hits = pipeline.search(scope, "invoice")
        self.assertEqual(len(hits), 1)
        self.assertFalse(pipeline.search(scope, "Page"))
        proof = pipeline.read_evidence(scope, hits[0]["chunk_id"])
        self.assertIn("Native invoice terms", proof["chunk"]["body"])
        self.assertTrue(
            any(
                locator["page"] == 1 and "region" in locator
                for locator in proof["locations"]
            )
        )

    def test_upload_accepts_explicit_nondefault_parser(self):
        parser = Parser(
            "special",
            "1",
            frozenset({"custom"}),
            lambda _: Parsed("Custom document"),
            default=False,
        )
        pipeline, _ = postgres_pipeline(self, parsers=[parser])
        client = document_client(self, pipeline)
        path = "/api/documents/local/handbook/upload"
        body = {
            "params": {"title": "Custom", "format": "custom"},
            "content": b"custom source",
        }
        unsupported = client.post(path, headers={"Idempotency-Key": "default"}, **body)
        self.assertEqual(unsupported.status_code, 415)
        body["params"]["overrides"] = (
            '{"parser_rules":[{"format":"custom","parser":"special"}]}'
        )
        selected = client.post(path, headers={"Idempotency-Key": "selected"}, **body)
        self.assertEqual(selected.status_code, 202, selected.text)
        self.assertTrue(pipeline.run_once("main"))
        scope = Scope("local", "handbook")
        generation = pipeline.read_generation(scope, selected.json()["document_id"])
        self.assertEqual(
            generation["metadata"]["parser"], {"name": "special", "version": "1"}
        )
        self.assertEqual(generation["markdown"], "Custom document")

    @unittest.skipUnless(
        importlib.util.find_spec("pymupdf"), "documents extra is missing"
    )
    def test_real_pdf_text_and_scanned_page(self):
        import pymupdf

        with pymupdf.open() as document:
            page = document.new_page(width=200, height=200)
            page.insert_text((10, 20), "native page")
            page = document.new_page(width=200, height=200)
            image = pymupdf.Pixmap(pymupdf.csRGB, 2, 2, bytes([0, 0, 0] * 4), False)
            page.insert_image(page.rect, pixmap=image)
            data = document.tobytes()
        parser = next(parser for parser in builtin_parsers() if parser.name == "pdf")
        parsed = parser.read(Snapshot(1, "upload", "pdf", data))
        self.assertIn("native page\n\n", parsed.markdown)
        self.assertEqual(parsed.assets[0].kind, "scanned_page")
        self.assertEqual(parsed.assets[0].location[0]["page"], 2)
        self.assertIn("region", parsed.source_blocks[0].locator)

    @unittest.skipUnless(importlib.util.find_spec("docx"), "documents extra is missing")
    def test_real_office_formats(self):
        from docx import Document
        from openpyxl import Workbook
        from pptx import Presentation

        doc = Document()
        doc.add_heading("Heading", level=2)
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Cell"
        workbook = Workbook()
        workbook.active.append(["Heading"])
        workbook.active.append(["Cell"])
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[0])
        slide.shapes.title.text = "Heading"
        slide.placeholders[1].text = "Cell"
        parser = next(parser for parser in builtin_parsers() if parser.name == "office")
        for fmt, document in (
            ("docx", doc),
            ("xlsx", workbook),
            ("pptx", presentation),
        ):
            with self.subTest(format=fmt):
                stream = io.BytesIO()
                document.save(stream)
                parsed = parser.read(Snapshot(1, "upload", fmt, stream.getvalue()))
                self.assertIn("## ", parsed.markdown)
                self.assertIn("Cell", parsed.markdown)
                self.assertTrue(
                    any(block.locator["type"] == fmt for block in parsed.source_blocks)
                )

    @unittest.skipUnless(
        importlib.util.find_spec("docx")
        and importlib.util.find_spec("openpyxl")
        and importlib.util.find_spec("pptx"),
        "documents extra is missing",
    )
    def test_corrupt_office_payloads_report_source_invalid(self):
        # 损坏文件防护分支曾引用未导入的 BadZipFile(触发 NameError),且三个库
        # 对"合法 ZIP 但缺 OOXML 部件"抛裸 KeyError——两类都必须归为
        # source_invalid,不能以 NameError/KeyError 冲垮解析管道。
        parser = next(parser for parser in builtin_parsers() if parser.name == "office")
        non_zip = b"definitely not a zip archive"
        plain_zip = io.BytesIO()
        with zipfile.ZipFile(plain_zip, "w") as archive:
            archive.writestr("hello.txt", "not an ooxml package")
        for fmt in ("docx", "xlsx", "pptx"):
            for label, payload in (
                ("non-zip", non_zip),
                ("plain-zip", plain_zip.getvalue()),
            ):
                with self.subTest(format=fmt, payload=label):
                    with self.assertRaises(PipelineError) as raised:
                        parser.read(Snapshot(1, "upload", fmt, payload))
                    self.assertEqual(raised.exception.code, "source_invalid")

    @unittest.skipUnless(
        importlib.util.find_spec("docx") and importlib.util.find_spec("pptx"),
        "documents extra is missing",
    )
    def test_office_pictures_become_assets(self):
        from docx import Document
        from pptx import Presentation
        from pptx.util import Inches

        png = _minimal_png()
        doc = Document()
        doc.add_paragraph("正文")
        doc.add_picture(io.BytesIO(png))
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[5])
        slide.shapes.add_picture(io.BytesIO(png), Inches(1), Inches(1))
        parser = next(p for p in builtin_parsers() if p.name == "office")
        for fmt, document in (("docx", doc), ("pptx", presentation)):
            with self.subTest(format=fmt):
                buffer = io.BytesIO()
                document.save(buffer)
                parsed = parser.read(Snapshot(1, "upload", fmt, buffer.getvalue()))
                self.assertEqual(len(parsed.assets), 1)
                self.assertTrue(parsed.assets[0].key.startswith("figure-"))
                self.assertEqual(parsed.assets[0].media_type, "image/png")
                self.assertEqual(parsed.assets[0].location[0]["type"], fmt)
                self.assertIn("![Figure](asset://figure-", parsed.markdown)

    def test_http_pipeline_search_and_historical_original(self):
        pipeline, _ = postgres_pipeline(
            self, adapters=Adapters(summary=lambda _: "摘要")
        )
        client = document_client(self, pipeline)
        path = "/api/documents/local/handbook%3Fcurrent%23zh"
        capabilities = client.get("/api/documents").json()
        self.assertTrue(capabilities["enabled"])
        self.assertEqual(capabilities["max_source_bytes"], pipeline.max_source_bytes)
        self.assertIn({"name": "pdf", "version": "2"}, capabilities["formats"]["pdf"])
        self.assertIn("pdf", capabilities["default_formats"])
        response = client.post(
            path,
            json={
                "kind": "manual",
                "title": "政策",
                "body": "退款期限为七天。",
                "request_key": "1",
            },
        )
        self.assertEqual(response.status_code, 202, response.text)
        pending = response.json()
        document = pending["document_id"]
        self.assertEqual(client.get(f"{path}/{document}").json()["title"], "政策")
        self.assertEqual(
            client.get(path).json(),
            {
                "items": [
                    {
                        "document_id": document,
                        "title": "政策",
                        "status": "pending",
                        "stage": "submission",
                    }
                ],
                "has_more": False,
            },
        )
        self.assertEqual(
            client.get("/api/documents/other/handbook%3Fcurrent%23zh").json(),
            {"items": [], "has_more": False},
        )
        self.assertEqual(
            client.get(path, params={"limit": 1, "offset": 1}).json(),
            {"items": [], "has_more": False},
        )
        while pipeline.run_once():
            pass
        self.assertEqual(client.get(path).json()["items"][0]["status"], "completed")
        version = f"{path}/{document}/generation"
        full = client.get(version).json()
        preview = client.get(f"{path}/{document}/preview").json()
        self.assertEqual(preview["markdown"], full["markdown"])
        self.assertEqual(preview["image_ocr"], [])
        self.assertIn("chunks", full)
        self.assertIn("outputs", full)
        self.assertNotIn("chunks", preview)
        self.assertNotIn("outputs", preview)
        response = client.get(f"{path}/search", params={"query": "退款"})
        self.assertEqual(response.status_code, 200, response.text)
        hit = response.json()["hits"][0]["chunk_id"]
        self.assertEqual(client.get(f"{path}/{document}").json()["status"], "completed")
        self.assertEqual(
            client.post(
                f"{path}/{document}/reprocess", json={"request_key": "2"}
            ).status_code,
            202,
        )
        while pipeline.run_once():
            pass
        evidence = client.get(f"{path}/evidence", params={"chunk_id": hit}).json()
        self.assertEqual(evidence["chunk"]["body"], "退款期限为七天。")
        original = client.get(evidence["original"]["url"])
        self.assertEqual(original.text, "退款期限为七天。")
        self.assertEqual(
            client.get(
                f"/api/documents/other/handbook%3Fcurrent%23zh/{document}"
            ).status_code,
            404,
        )
