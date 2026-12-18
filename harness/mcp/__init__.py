"""原生 MCP 工具引用及调用错误。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MCPToolReference:
    server: str
    name: str
    alias: str

    @property
    def route(self) -> tuple[str, str]:
        return self.server, self.name


class MCPToolError(Exception):
    """向工具中间件传递已分类、可安全记录的远端调用错误。"""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        super().__init__(message)
