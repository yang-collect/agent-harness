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


def _max_source_bytes_from_env() -> int:
    """与 server 侧 DocumentPipeline.max_source_bytes 同源的请求体上限。

    部署侧调整 server 限额时,以环境变量 HARNESS_DOCUMENT_MAX_SOURCE_BYTES
    把 OCR 服务对齐到同一数值;两侧独立取值会出现 server 收下、OCR 413
    的静默失配。配置非法在启动期显式失败。
    """
    raw = os.getenv("HARNESS_DOCUMENT_MAX_SOURCE_BYTES")
    if not raw:
        return 25 * 1024 * 1024
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError(
            "HARNESS_DOCUMENT_MAX_SOURCE_BYTES must be an integer"
        ) from error
    if value <= 0:
        raise RuntimeError("HARNESS_DOCUMENT_MAX_SOURCE_BYTES must be positive")
    return value


_max_source_bytes = _max_source_bytes_from_env()
_max_edge = 2200


def engine():
    """惰性初始化并返回版面解析引擎 PP-StructureV3 的全局单例。

    首次调用才加载模型，按环境变量 OCR_CPU_THREADS 设置 CPU 线程数，
    并关闭本服务用不到的识别能力；加载结果缓存供后续调用复用。
    """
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
    """惰性初始化并返回图内文字识别引擎 PaddleOCR 的全局单例。

    与 engine() 一样按需加载、缓存复用，只启用检测与识别，关闭文档
    方向分类等额外能力。
    """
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
    """把 PIL 图像转为 RGB 的 numpy 数组，并按最长边 _max_edge 约束缩放。

    transpose 为 True 时先按 EXIF 信息转正方向；upscale 为 True 时允许
    最长边放大至多 1.5 倍以提升小字精度，否则只缩小不放大。
    """
    frame = (ImageOps.exif_transpose(image) if transpose else image).convert("RGB")
    scale = min(1.5 if upscale else 1.0, _max_edge / max(frame.size))
    if scale != 1:
        size = tuple(max(1, round(side * scale)) for side in frame.size)
        frame = frame.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(frame)


def pages(data: bytes, fmt: str):
    """按页产出待识别的图像数组，作为版面解析的输入。

    PDF 用 pymupdf 逐页渲染，缩放比例保证最长边不超过 _max_edge；
    图片格式逐帧产出（多帧文件每帧一页）并按 EXIF 转正方向。
    """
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
    """逐页执行版面解析，返回按页码排列的版面块列表。

    推理全程持有模块级锁串行执行；每个块输出 label、content 以及除以
    页面尺寸后归一化到 [0,1] 的 bbox 坐标。
    """
    output = []
    # PaddleOCR 推理器非线程安全，CPU 推理内存还随并发线性增长；推理全程持锁
    # 串行，宁可排队也不并发。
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
    """对单张图片执行文字识别，返回过滤空行后的文本行与归一化坐标。

    放大图像只为提升小字识别精度，坐标除以渲染尺寸归一化到 [0,1]，
    缩放不影响返回值；不做 EXIF 转正，坐标空间与调用方持有的原件一致。
    """
    # 行坐标最终除以渲染尺寸归一化到 [0,1] 返回（见下方 region），upscale 放大
    # 只为提升小字识别精度，归一化会抵消缩放。transpose 必须为 False：调用方
    # 拿原件字节裁图，坐标空间须与原件方向一致（与 pages() 版面路径的 EXIF
    # 转正刻意不同）。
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
    """返回健康检查结果，loaded 表示版面解析引擎是否已加载。"""
    return {"engine": "paddleocr", "loaded": _engine is not None}


@app.exception_handler(ClientDisconnect)
async def client_disconnect(_request: Request, _error: ClientDisconnect) -> Response:
    """把客户端断开异常转换为 499 响应，避免产生 500 噪音。"""
    # 客户端已断开，响应无法送达；按约定码收尾，避免 500 噪音。
    return Response(status_code=499)


async def read_body(request: Request) -> bytes:
    """流式读取请求体并返回完整字节。

    累计大小超过 _max_source_bytes 抛出 413，请求体为空抛出 422。
    """
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > _max_source_bytes:
            raise HTTPException(413, "Document exceeds the size limit")
        data.extend(chunk)
    if not data:
        raise HTTPException(422, "Document is empty")
    return bytes(data)


async def infer(request: Request, function, *args) -> dict:
    """读取请求体后在线程池中执行同步推理函数，返回推理结果。

    PDF 或图片非法（损坏、超过解压上限）映射为 422；其余异常记录日志
    后统一抛出 500，不向客户端泄露内部细节。
    """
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
    """处理 /parse 请求：校验文档格式后执行版面解析并返回结果。"""
    if format not in {"pdf", "png", "jpg", "webp", "tiff", "bmp"}:
        raise HTTPException(415, "Unsupported document format")
    return await infer(request, parse, format)


@app.post("/recognize")
async def recognize_image(request: Request) -> dict:
    """处理 /recognize 请求：对上传图片执行文字识别并返回结果。"""
    return await infer(request, recognize)
