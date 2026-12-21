"""本地 Harness 工作区服务的命令行入口,通过 uvicorn 启动。"""

import argparse
from contextlib import ExitStack, asynccontextmanager
from functools import partial
from os import getenv
from pathlib import Path

import uvicorn

from harness.config import load_global_config
from server.app import CONFIG_DIR, DEFAULT_SSE_FLUSH_INTERVAL_MS, create_app
from server.document_worker import DocumentWorkerConfig, document_worker_process


def main() -> None:
    """解析命令行参数并启动本地 Harness 服务。"""
    parser = argparse.ArgumentParser(description="Run the local Harness workspace.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--global-config",
        type=Path,
        default=CONFIG_DIR / "global.yaml",
        help="Harness global YAML. Use config/demo.yaml for the offline demo.",
    )
    parser.add_argument(
        "--agent-config", type=Path, default=CONFIG_DIR / "assistant.yaml"
    )
    parser.add_argument(
        "--sse-flush-interval-ms",
        type=int,
        default=DEFAULT_SSE_FLUSH_INTERVAL_MS,
        help="SSE batching window in milliseconds after the first delta (default: %(default)s, 0: immediate).",
    )
    parser.add_argument(
        "--documents-dsn",
        default=getenv("HARNESS_DOCUMENTS_DSN"),
        help="Enable the document pipeline using a PostgreSQL connection string.",
    )
    parser.add_argument(
        "--document-allowed-host",
        action="append",
        default=[],
        help="Allow snapshot and image downloads from this host. Repeat for more hosts.",
    )
    parser.add_argument(
        "--document-model",
        help="Model name from the global YAML for document enrichment and vision.",
    )
    parser.add_argument(
        "--document-ocr-language",
        help="Enable Tesseract OCR with a language such as chi_sim+eng.",
    )
    parser.add_argument(
        "--document-paddleocr-url",
        default=getenv("HARNESS_DOCUMENT_PADDLEOCR_URL"),
        help="PP-StructureV3 parse endpoint, such as http://127.0.0.1:18080/parse.",
    )
    parser.add_argument(
        "--document-paddleocr-text-url",
        default=getenv("HARNESS_DOCUMENT_PADDLEOCR_TEXT_URL"),
        help="PP-OCRv5 image endpoint, such as http://127.0.0.1:18080/recognize.",
    )
    parser.add_argument(
        "--document-oxr-url",
        default=getenv("HARNESS_DOCUMENT_OXR_URL"),
        help="OXR sync parse endpoint, such as http://127.0.0.1:18081/v1/parse/sync.",
    )
    args = parser.parse_args()
    if args.sse_flush_interval_ms < 0:
        parser.error("--sse-flush-interval-ms must be non-negative")
    documents = None
    document_worker = None
    if args.documents_dsn:
        model = None
        if args.document_model:
            models = load_global_config(args.global_config).models
            if args.document_model not in models:
                parser.error("--document-model must name a model in the global YAML")
            model = models[args.document_model].to_llm_config()
        oxr_api_key = getenv("HARNESS_DOCUMENT_OXR_API_KEY")
        # 配置缺失在启动期显式失败,而不是带着哑值伪装成运行期 ocr_failed。
        if args.document_oxr_url and not (oxr_api_key and oxr_api_key.strip()):
            parser.error(
                "--document-oxr-url requires HARNESS_DOCUMENT_OXR_API_KEY to be set"
            )
        config = DocumentWorkerConfig(
            dsn=args.documents_dsn,
            allowed_hosts=tuple(args.document_allowed_host),
            model=model,
            ocr_language=args.document_ocr_language,
            paddleocr_url=args.document_paddleocr_url,
            paddleocr_text_url=args.document_paddleocr_text_url,
            oxr_url=args.document_oxr_url,
            oxr_api_key=oxr_api_key or "",
        )
        documents = config.build_pipeline()
        document_worker = partial(document_worker_process, config)
    with ExitStack() as resources:
        if documents is not None:
            resources.callback(documents.close)
        app = create_app(
            args.global_config,
            args.agent_config,
            sse_flush_interval_ms=args.sse_flush_interval_ms,
            documents=documents,
            document_worker=document_worker,
        )
        if documents is not None:
            lifespan = app.router.lifespan_context

            @asynccontextmanager
            async def document_lifespan(app):
                # Uvicorn 可能在 lifespan 结束后重新发出停机信号。
                with resources.pop_all():
                    async with lifespan(app) as state:
                        yield state

            app.router.lifespan_context = document_lifespan
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=args.port,
            timeout_graceful_shutdown=5,
        )


if __name__ == "__main__":
    main()
