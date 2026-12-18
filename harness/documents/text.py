def normalize_document_text(value: str) -> str:
    """替换 PostgreSQL 文本字段不支持的 NUL，保留源码点偏移。"""
    return value.replace("\x00", "\ufffd")
