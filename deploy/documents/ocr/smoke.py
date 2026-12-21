"""用一页含正文、插图和表格的扫描 PDF 验证 OCR、索引和原文定位。"""

import argparse
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import pymupdf


def scanned_report() -> bytes:
    """生成一页含正文、插图和表格的「扫描件」PDF 字节。

    先在矢量页上绘制标题、两段正文、柱状插图与 4 行物料表格，再按 2 倍
    分辨率栅格化并嵌入新页模拟扫描效果，作为冒烟测试的上传文档。
    """
    with pymupdf.open() as original, pymupdf.open() as scan:
        page = original.new_page(width=600, height=770)
        page.insert_text(
            (48, 73), "Warehouse quarterly report", fontsize=25, fontname="hebo"
        )
        page.insert_textbox(
            (48, 100, 280, 184),
            "The warehouse processed three material groups during the quarter. "
            "Inventory is counted at the end of each month.",
            fontsize=13,
        )
        page.insert_textbox(
            (318, 100, 552, 184),
            "Regional teams use the figures below to reconcile shipments. "
            "All figures represent individual units.",
            fontsize=13,
        )
        page.draw_rect((48, 200, 552, 252), fill=(0.9, 0.94, 0.98))
        for left, right, color in [
            (64, 197, (0.2, 0.5, 0.8)),
            (197, 335, (0.3, 0.7, 0.5)),
            (335, 536, (0.7, 0.4, 0.2)),
        ]:
            page.draw_rect((left, 214, right, 237), fill=color, width=0)
        page.insert_text(
            (48, 274), "Figure 1. Distribution by material group", fontsize=12
        )

        left, top, width, height = 48, 320, 168, 42
        rows = [
            ("Material", "North", "South"),
            ("Aluminum", "120", "240"),
            ("Copper", "350", "410"),
            ("Zinc", "460", "570"),
        ]
        for row_idx, row in enumerate(rows):
            for col_idx, text in enumerate(row):
                x, y = left + col_idx * width, top + row_idx * height
                page.draw_rect((x, y, x + width, y + height), width=1)
                page.insert_text((x + 12, y + 27), text, fontsize=15)

        raster = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        scan.new_page(width=600, height=770).insert_image(page.rect, pixmap=raster)
        return scan.tobytes(deflate=True)


def get_json(url: str, data: bytes | None = None, request_key: str = "") -> dict:
    """请求给定 URL 并把响应解析为 JSON 返回。

    data 非空时发起 POST，附带 PDF Content-Type 与幂等键请求头，否则
    发起 GET；超时固定 30 秒。
    """
    headers = (
        {"Idempotency-Key": request_key, "Content-Type": "application/pdf"}
        if data
        else {}
    )
    with urlopen(Request(url, data=data, headers=headers), timeout=30) as response:
        return json.load(response)


def verify(base: str, engine: str, document: bytes, timeout: float) -> None:
    """上传文档并等待 OCR 发布完成，校验表格行、正文与原文定位全部可用。

    以随机后缀创建文档，按参数指定的解析引擎上传并轮询状态直到
    searchable；超时或任务失败直接 SystemExit。随后断言表格行同时包含
    Copper、350 与 410，正文包含 warehouse processed，最后确认 Copper
    的搜索命中带第一页 region 与 row 的证据跳转，全部通过才打印成功。
    """
    suffix = uuid4().hex[:10]
    root = f"{base.rstrip('/')}/api/documents/local/ocr-smoke-{suffix}"
    params = urlencode(
        {
            "title": "Warehouse report",
            "format": "pdf",
            "overrides": json.dumps(
                {
                    "parser_rules": [{"format": "pdf", "parser": engine}],
                    "image": {"caption": False, "ocr": False},
                    "enrichment": {"summary": False},
                }
            ),
        }
    )
    submitted = get_json(f"{root}/upload?{params}", document, suffix)
    status_url = f"{root}/{submitted['document_id']}"
    deadline = time.monotonic() + timeout
    while True:
        status = get_json(status_url)
        if status["searchable"]:
            break
        if status["status"] in {"failed", "cancelled"} or time.monotonic() >= deadline:
            raise SystemExit(f"OCR publication failed at {status_url}: {status}")
        time.sleep(2)

    generation = get_json(f"{status_url}/generation")
    markdown = generation["markdown"]
    html_rows = re.findall(
        r"<tr\b[^>]*>.*?</tr\s*>", markdown, re.IGNORECASE | re.DOTALL
    )
    table_rows = html_rows + [
        line for line in markdown.splitlines() if line.startswith("|")
    ]
    if not any(
        all(value in row for value in ("Copper", "350", "410")) for row in table_rows
    ):
        raise SystemExit(
            f"OCR did not place Copper, 350 and 410 in the same row:\n{markdown}"
        )
    if "warehouse processed" not in markdown.casefold():
        raise SystemExit(f"Expected a recognized paragraph:\n{markdown}")
    hits = get_json(f"{root}/search?query=Copper")["hits"]
    for hit in hits:
        params = urlencode({"chunk_id": hit["chunk_id"]})
        evidence = get_json(f"{root}/evidence?{params}")
        if any(
            jump["url"].endswith("#page=1")
            and jump["locator"].get("region")
            and jump["locator"].get("row")
            for jump in evidence["jumps"]
        ):
            print(
                f"{engine}: table row, text, search and page/region evidence verified"
            )
            print(status_url)
            return
    raise SystemExit(
        "Copper was not searchable with a table row and original page region"
    )


def main() -> None:
    """解析命令行参数并执行冒烟验证。

    默认生成扫描件后走 verify 完整校验；指定 --write-fixture 时只把
    生成的 PDF 写入指定路径，不发任何请求。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", choices=("paddleocr", "oxr"), default="paddleocr")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--write-fixture", type=Path)
    args = parser.parse_args()
    document = scanned_report()
    if args.write_fixture:
        args.write_fixture.write_bytes(document)
    else:
        verify(args.base, args.engine, document, args.timeout)


if __name__ == "__main__":
    main()
