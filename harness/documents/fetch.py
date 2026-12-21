"""带域名、网络地址与响应体限制的远程快照客户端。"""

import http.client
import ipaddress
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as ResolveTimeoutError
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

from .types import PipelineError

# 连接钉定 IP 依赖 http.client 的私有连接工厂属性(实例属性,由 __init__ 写入);
# 若上游版本移除该属性,补丁会静默失效并回退为按主机名连接,失去 DNS 重绑定
# 防护。导入期探测一次并显式失败。
if not hasattr(http.client.HTTPConnection("localhost"), "_create_connection"):
    raise RuntimeError(
        "http.client no longer sets _create_connection; "
        "RemoteFetcher's IP pinning patch needs to be updated"
    )


# getaddrinfo 没有超时参数,放到独立线程里限时等待,避免 DNS 卡死拖住整个 worker。
_RESOLVE_TIMEOUT_SECONDS = 10.0


def _resolve_addresses(host: str, port: int) -> list[str]:
    """在限时线程里解析主机地址，返回去重后的 IP 列表。

    getaddrinfo 没有超时参数，放到单线程池里限时等待，超时抛
    可重试的 remote_unavailable；结果保留解析器返回的顺序。
    """
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(socket.getaddrinfo, host, port, type=socket.SOCK_STREAM)
    try:
        infos = future.result(timeout=_RESOLVE_TIMEOUT_SECONDS)
    except ResolveTimeoutError as error:
        raise PipelineError(
            "remote_unavailable", f"Resolving {host} timed out", retryable=True
        ) from error
    finally:
        # 超时后不等待废弃线程,由解析器自行结束;调用方按不可用重试。
        pool.shutdown(wait=False)
    # 保留解析器顺序(RFC 6724),去重后交由调用方按序尝试。
    return list(dict.fromkeys(info[4][0] for info in infos))


@dataclass(frozen=True)
class Download:
    data: bytes
    media_type: str
    filename: str | None = None


class RemoteFetcher:
    """按允许域名和公网地址下载原件及远程图片。"""

    def __init__(
        self, allowed_hosts: set[str], max_bytes: int, timeout: float = 15
    ) -> None:
        """登记允许域名（转小写并去掉结尾点）、响应体上限与超时秒数。"""
        self.allowed_hosts = {host.casefold().rstrip(".") for host in allowed_hosts}
        self.max_bytes = max_bytes
        self.timeout = timeout

    def __call__(self, url: str) -> Download:
        """校验并下载远程原件，返回响应体、媒体类型与文件名。

        URL 必须是允许域名上的 HTTP 或 HTTPS 且只用默认端口；解析
        出的地址须全部为公网单播地址，连接时按序钉定 IP 以防 DNS
        重绑定。响应边读边核对总量与截止时间，超限抛
        source_too_large，网络失败归为可重试的 remote_unavailable。
        """
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").encode("idna").decode().rstrip(".")
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except (ValueError, UnicodeError) as error:
            raise PipelineError("invalid_url", "Invalid HTTP(S) source URL") from error
        if (
            parts.scheme not in {"http", "https"}
            or host.casefold() not in self.allowed_hosts
            or parts.username is not None
            or port != (443 if parts.scheme == "https" else 80)
        ):
            raise PipelineError(
                "remote_not_allowed", "The source host or port is not allowed"
            )
        try:
            addresses = _resolve_addresses(host, port)
            parsed_addresses = [ipaddress.ip_address(address) for address in addresses]
            if not parsed_addresses or any(
                not ip.is_global or ip.is_multicast for ip in parsed_addresses
            ):
                raise PipelineError(
                    "remote_not_allowed",
                    "Source addresses must be public unicast addresses",
                )
            connection_class = (
                http.client.HTTPSConnection
                if parts.scheme == "https"
                else http.client.HTTPConnection
            )
            deadline = time.monotonic() + self.timeout
            connection = None
            last_error: OSError | None = None
            # 按解析器顺序逐个尝试已校验的地址,任一连上即用之;TLS 仍以原域名验证证书。
            for address in addresses:
                candidate = connection_class(host, port, timeout=self.timeout)
                candidate._create_connection = lambda dest, timeout, source, address=address: (
                    socket.create_connection((address, dest[1]), timeout, source)
                )
                try:
                    candidate.connect()
                except OSError as error:
                    last_error = error
                    candidate.close()
                    continue
                connection = candidate
                break
            if connection is None:
                assert last_error is not None
                raise last_error
            try:
                path = urlunsplit(
                    (
                        "",
                        "",
                        quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~"),
                        quote(parts.query, safe="%/?@!$&'()*+,;=:-._~"),
                        "",
                    )
                )
                connection.request(
                    "GET", path, headers={"User-Agent": "Harness-DocumentPipeline/1"}
                )
                response = connection.getresponse()
                if response.status != 200:
                    raise PipelineError(
                        "remote_http_error",
                        f"Source server returned HTTP {response.status}",
                        retryable=response.status == 429
                        or 500 <= response.status <= 599,
                    )
                if response.length is not None and response.length > self.max_bytes:
                    raise PipelineError(
                        "source_too_large", "Remote source exceeds the byte limit"
                    )
                data = bytearray()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    if connection.sock is not None:
                        connection.sock.settimeout(remaining)
                    part = response.read1(min(65536, self.max_bytes + 1 - len(data)))
                    if not part:
                        break
                    data.extend(part)
                    if len(data) > self.max_bytes:
                        raise PipelineError(
                            "source_too_large", "Remote source exceeds the byte limit"
                        )
                if response.length:
                    raise ConnectionError("Incomplete response")
                return Download(
                    bytes(data),
                    response.headers.get_content_type(),
                    response.headers.get_filename(),
                )
            finally:
                connection.close()
        except (OSError, http.client.HTTPException) as error:
            raise PipelineError(
                "remote_unavailable", "Source server is unavailable", retryable=True
            ) from error
