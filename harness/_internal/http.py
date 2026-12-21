"""为带鉴权的服务客户端提供的 HTTP 处理器。"""

from urllib.request import HTTPRedirectHandler


class NoRedirects(HTTPRedirectHandler):
    """禁止重定向,让凭据始终留在配置的端点上。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """返回 None 拒绝跟随重定向，让凭据始终留在配置的端点上。"""
        # 返回 None 表示拒绝跟随重定向,避免 Authorization 等凭据被带往其他主机。
        return None
