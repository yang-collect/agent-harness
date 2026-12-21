"""原生 MCP 工具引用及调用错误。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MCPToolReference:
    server: str
    name: str
    alias: str

    @property
    def route(self) -> tuple[str, str]:
        """返回工具在服务端目录中的 (server, name) 路由键。"""
        return self.server, self.name


class MCPToolError(Exception):
    """向工具中间件传递已分类、可安全记录的远端调用错误。"""

    def __init__(self, kind: str, message: str) -> None:
        """保存错误的分类 kind，message 按惯例交给 Exception 基类。"""
        self.kind = kind
        super().__init__(message)
