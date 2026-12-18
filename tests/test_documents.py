import importlib.util
import io
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from os import getenv
from unittest.mock import patch
from uuid import uuid4

from langchain_core.messages import AIMessage
from sqlalchemy import event, select, text
from sqlalchemy.exc import DataError, OperationalError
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
    _pdf_needs_ocr,
    builtin_parsers,
    normalize,
    pdf_page_kind,
)
from harness.documents.schema import documents, task_outputs, tasks
from harness.documents.store import postgres_engine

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


class ExactIndex:
    max_tokens = 10_000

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
        for ratio, length, expected in (
            (0.50, 200, "scanned_page"),
            (0.10, 9, "scanned_page"),
            (0.10, 10, "text"),
            (0.09, 0, "text"),
        ):
            self.assertEqual(pdf_page_kind(ratio, length), expected)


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
            ("external", ExternalIndex(), 2),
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
                reads = []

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
                worker = threading.Thread(target=self.pipeline.run_once, args=("main",))
                worker.start()
                try:
                    self.assertTrue(entered.wait(3))
                    competing = self.make_pipeline(
                        parsers=self.pipeline.parsers.values()
                    )
                    if action == "supersede":
                        replacement = competing.reprocess(
                            self.scope, document, request_key="replacement"
                        )
                        pending = competing.get_status(self.scope, document)
                        self.assertEqual(pending["attempt_id"], replacement["attempt_id"])
                        self.assertEqual(pending["task_counts"], {"main": {"queued": 1}})
                        self.assertTrue(competing.run_once("main"))
                    elif action == "cancel":
                        competing.cancel(self.scope, document, result["attempt_id"])
                    else:
                        self.tick += 2
                        self.assertTrue(competing.run_once("main"))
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

        parser = Parser("remote", "1", frozenset({"md"}), parse)
        self.pipeline = self.make_pipeline(fetch=fetch, parsers=[parser])
        source = dict(connector_id="catalog", external_id="item")
        document = self.pipeline.submit(
            self.scope, Source("external", b"Previous body", "md", **source),
            "Previous title", request_key="local",
        )["document_id"]
        self.pipeline.run_once("main")
        previous = self.pipeline.get_status(self.scope, document)["active_generation"]
        self.pipeline.submit(
            self.scope,
            Source("external", format="md", url="https://example.org/note.md", **source),
            "Remote title",
            {"tasks": {"retry_delay_seconds": []}},
            "remote",
        )
        self.pipeline.run_once("main")
        self.assertEqual(
            self.pipeline.get_status(self.scope, document)["active_generation"], previous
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
        self.assertEqual(current["metadata"]["parser"], {"name": "remote", "version": "1"})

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
        changed = self.pipeline.submit(self.scope, source, "", overrides, "changed")
        duplicate = self.pipeline.submit(self.scope, source, "", overrides, "duplicate")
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
        doc = pipeline.submit(scope, snapshot, "", options, "hybrid")["document_id"]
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
