"""带域名、网络地址与响应体限制的远程快照客户端。"""

import http.client
import ipaddress
import socket
import time
from dataclasses import dataclass
from urllib.parse import quote, urlsplit, urlunsplit

from .types import PipelineError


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
        self.allowed_hosts = {host.casefold().rstrip(".") for host in allowed_hosts}
        self.max_bytes = max_bytes
        self.timeout = timeout

    def __call__(self, url: str) -> Download:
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
            addresses = {
                info[4][0]
                for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            }
            parsed_addresses = [ipaddress.ip_address(address) for address in addresses]
            if not parsed_addresses or any(
                not ip.is_global or ip.is_multicast for ip in parsed_addresses
            ):
                raise PipelineError(
                    "remote_not_allowed",
                    "Source addresses must be public unicast addresses",
                )
            address = min(addresses)
            connection_class = (
                http.client.HTTPSConnection
                if parts.scheme == "https"
                else http.client.HTTPConnection
            )
            connection = connection_class(host, port, timeout=self.timeout)
            # 连接到已校验的 IP，TLS 仍使用原域名验证证书。
            connection._create_connection = lambda dest, timeout, source: (
                socket.create_connection((address, dest[1]), timeout, source)
            )
            deadline = time.monotonic() + self.timeout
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
