"""在 Docker 中提供 PP-StructureV3 版面解析和 PP-OCRv5 图内文字识别。"""

import logging
import os
from io import BytesIO
from threading import Lock

import numpy as np
import pymupdf
from fastapi import FastAPI, HTTPException, Request
from paddleocr import PaddleOCR, PPStructureV3
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.responses import Response

app = FastAPI()
logger = logging.getLogger(__name__)
_lock = Lock()
_engine = None
_text_engine = None
_max_source_bytes = 25 * 1024 * 1024
_max_edge = 2200


def engine():
    global _engine
    if _engine is None:
        _engine = PPStructureV3(
            device="cpu",
            cpu_threads=int(os.getenv("OCR_CPU_THREADS", "4")),
            enable_mkldnn=False,
            layout_detection_model_name="PP-DocLayout-M",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            use_region_detection=False,
            use_chart_recognition=False,
            use_formula_recognition=False,
            use_seal_recognition=False,
            use_table_recognition=True,
        )
    return _engine


def text_engine():
    global _text_engine
    if _text_engine is None:
        _text_engine = PaddleOCR(
            device="cpu",
            cpu_threads=int(os.getenv("OCR_CPU_THREADS", "4")),
            enable_mkldnn=False,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="PP-OCRv5_mobile_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
    return _text_engine


def image_rgb(image, *, transpose: bool, upscale: bool = False):
    frame = (ImageOps.exif_transpose(image) if transpose else image).convert("RGB")
    scale = min(1.5 if upscale else 1.0, _max_edge / max(frame.size))
    if scale != 1:
        size = tuple(max(1, round(side * scale)) for side in frame.size)
        frame = frame.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(frame)


def pages(data: bytes, fmt: str):
    if fmt == "pdf":
        with pymupdf.open(stream=data, filetype="pdf") as document:
            for page in document:
                scale = min(2.5, _max_edge / max(page.rect.width, page.rect.height))
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale))
                yield np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                    pixmap.height, pixmap.width, 3
                )
    else:
        with Image.open(BytesIO(data)) as image:
            for index in range(getattr(image, "n_frames", 1)):
                image.seek(index)
                yield image_rgb(image, transpose=True)


def parse(data: bytes, fmt: str) -> dict:
    output = []
    with _lock:
        for page, rgb in enumerate(pages(data, fmt), 1):
            height, width = rgb.shape[:2]
            result = next(iter(engine().predict(rgb[:, :, ::-1].copy()))).json["res"]
            blocks = [
                {
                    "label": block["block_label"],
                    "content": block["block_content"],
                    "bbox": [
                        float(value) / size
                        for value, size in zip(
                            block["block_bbox"],
                            (width, height, width, height),
                            strict=True,
                        )
                    ],
                }
                for block in result["parsing_res_list"]
            ]
            output.append({"page": page, "blocks": blocks})
    return {"pages": output}


def recognize(data: bytes) -> dict:
    # 文字框使用图片像素坐标，便于按 PDF 中的放置矩阵回跳。
    with Image.open(BytesIO(data)) as image:
        rgb = image_rgb(image, transpose=False, upscale=True)
    height, width = rgb.shape[:2]
    with _lock:
        result = next(iter(text_engine().predict(rgb[:, :, ::-1].copy()))).json["res"]
    lines = []
    for text, box, confidence in zip(
        result["rec_texts"], result["rec_boxes"], result["rec_scores"], strict=True
    ):
        region = [
            min(1.0, max(0.0, float(value) / size))
            for value, size in zip(box, (width, height, width, height), strict=True)
        ]
        if text.strip() and region[0] < region[2] and region[1] < region[3]:
            lines.append(
                {"text": text, "region": region, "confidence": float(confidence)}
            )
    return {"lines": lines}


@app.get("/health")
def health() -> dict:
    return {"engine": "paddleocr", "loaded": _engine is not None}


@app.exception_handler(ClientDisconnect)
async def client_disconnect(_request: Request, _error: ClientDisconnect) -> Response:
    # 客户端已断开，响应无法送达；按约定码收尾，避免 500 噪音。
    return Response(status_code=499)


async def read_body(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > _max_source_bytes:
            raise HTTPException(413, "Document exceeds the size limit")
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "Document is empty")
    return bytes(data)


async def infer(request: Request, function, *args) -> dict:
    data = await read_body(request)
    try:
        return await run_in_threadpool(function, data, *args)
    except (
        pymupdf.FileDataError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(422, "Invalid PDF or image") from None
    except Exception:
        logger.exception("PaddleOCR inference failed")
        raise HTTPException(500, "PaddleOCR inference failed") from None


@app.post("/parse")
async def parse_document(request: Request, format: str) -> dict:
    if format not in {"pdf", "png", "jpg", "webp", "tiff", "bmp"}:
        raise HTTPException(415, "Unsupported document format")
    return await infer(request, parse, format)


@app.post("/recognize")
async def recognize_image(request: Request) -> dict:
    return await infer(request, recognize)
