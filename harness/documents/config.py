"""处理配置的默认值、逐层合并和校验。"""

from copy import deepcopy
from math import isfinite

from .types import PipelineError

DEFAULTS = {
    "parser_rules": [],
    "chunking": {
        "strategy": "auto",
        "mode": "flat",
        "size": 512,
        "overlap": 80,
        "parent_size": 4096,
        "child_size": 384,
        "separators": ["\n\n", "\n", "。"],
    },
    "index": {"enabled": True, "batch_size": 200},
    "image": {
        "enabled": True,
        "policy": "smartocr",
        "caption": True,
        "ocr": True,
        "ocr_on_unobserved": True,
    },
    "enrichment": {"summary": True, "questions": False, "graph": False, "wiki": False},
    "tasks": {
        "max_deliveries": 4,
        "retry_delay_seconds": [5, 30, 120],
        "lease_seconds": 60,
    },
}


def _invalid(key: str) -> None:
    """抛出带配置路径的 invalid_config 错误。"""
    raise PipelineError("invalid_config", f"Invalid configuration at {key}")


def _merge(target: dict, overrides: dict, path: str = "") -> None:
    """把覆盖层逐键合并进默认配置，就地修改 target。

    只允许覆盖默认配置已有的键，嵌套字典递归合并，标量须与默认
    值类型一致（整数不放宽为浮点）；不合法时按路径抛
    invalid_config。
    """
    if not isinstance(overrides, dict):
        _invalid(path or "config")
    for key, value in overrides.items():
        name = f"{path}.{key}" if path else key
        if key not in target:
            _invalid(name)
        default = target[key]
        if isinstance(default, dict):
            _merge(default, value, name)
        else:
            if (
                not isinstance(value, type(default))
                or isinstance(default, int)
                and type(value) is not type(default)
            ):
                _invalid(name)
            target[key] = deepcopy(value)


def effective_config(*layers: dict | None) -> dict:
    """按传入顺序合并到默认配置，嵌套字典逐键合并，列表整项替换。"""
    config = deepcopy(DEFAULTS)
    for layer in layers:
        if layer is not None:
            _merge(config, layer)
    for rule in config["parser_rules"]:
        if (
            not isinstance(rule, dict)
            or not {"format", "parser"} <= rule.keys()
            or rule.keys() - {"format", "parser", "version"}
        ):
            _invalid("parser_rules")
        if any(
            not isinstance(value, str) or not value.strip() for value in rule.values()
        ):
            _invalid("parser_rules")
    chunking = config["chunking"]
    if chunking["strategy"] in ("", "legacy"):
        chunking["strategy"] = "recursive"
    if chunking["strategy"] not in {"auto", "recursive", "heading", "heuristic"}:
        _invalid("chunking.strategy")
    if chunking["mode"] not in {"flat", "parent_child"}:
        _invalid("chunking.mode")
    if any(not isinstance(s, str) or not s for s in chunking["separators"]):
        _invalid("chunking.separators")
    for key in ("size", "parent_size", "child_size"):
        if chunking[key] <= 0:
            _invalid(f"chunking.{key}")
    if chunking["overlap"] < 0:
        _invalid("chunking.overlap")
    if config["index"]["batch_size"] <= 0:
        _invalid("index.batch_size")
    if config["image"]["policy"] not in {"default", "smartocr"}:
        _invalid("image.policy")
    tasks = config["tasks"]
    for key in ("max_deliveries", "lease_seconds"):
        if tasks[key] <= 0:
            _invalid(f"tasks.{key}")
    if any(
        type(delay) not in (int, float)
        or delay < 0
        or type(delay) is float
        and not isfinite(delay)
        for delay in tasks["retry_delay_seconds"]
    ):
        _invalid("tasks.retry_delay_seconds")
    return config
