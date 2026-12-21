"""从 Nacos AI 注册表读取已发布的 Prompt 与 Skill。"""

import io
import json
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from harness._internal.http import NoRedirects
from harness.skills import SkillError, SkillRegistry

_LOGIN_PATH = "/v3/auth/user/login"
_PROMPT_PATH = "/v3/client/ai/prompt"
_SKILL_PATH = "/v3/client/ai/skills"
# 响应与 Skill 包的大小、条目上限,用于防范异常或恶意的超大资源。
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_MAX_SKILL_BYTES = 50 * 1024 * 1024
_MAX_SKILL_ENTRIES = 500
# 令牌缓存的提前刷新余量与缺省 TTL;服务端拒绝时仍会即时刷新。
_TOKEN_REFRESH_MARGIN_SECONDS = 60.0
_DEFAULT_TOKEN_TTL_SECONDS = 3600.0


class NacosError(RuntimeError):
    """Nacos 认证或资源加载失败时抛出。"""


class NacosHTTPError(NacosError):
    """Nacos 返回非 2xx 状态码;携带状态码供令牌失效判定。"""

    def __init__(self, message: str, status_code: int) -> None:
        """记录错误消息与 HTTP 状态码，供令牌失效判定使用。"""
        super().__init__(message)
        self.status_code = status_code


class NacosClient:
    """Nacos HTTP API 的只读客户端,base_url 可包含服务端配置的上下文路径。"""

    def __init__(
        self,
        base_url: str,
        *,
        username: str,
        password: str,
        namespace_id: str = "public",
        timeout: float = 10.0,
    ) -> None:
        """校验并保存 Nacos 连接参数，初始化空的访问令牌缓存。

        base_url 必须是不含凭据、查询串与片段的 HTTP(S) URL，非法时抛出
        ValueError；令牌在后续资源加载中跨请求复用。
        """
        url = urlsplit(base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "Nacos base_url must be an HTTP(S) URL without credentials, query, or fragment"
            )
        self._base_url = base_url.rstrip("/")
        self._username = username
        self._password = password
        self._namespace_id = namespace_id
        self._timeout = timeout
        # 访问令牌缓存:跨资源加载复用登录结果,由 _access_token 维护过期与失效。
        self._token_lock = Lock()
        self._token: str | None = None
        self._token_expires_at = 0.0

    def load_prompt(
        self, prompt_key: str, *, version: str | None = None, label: str | None = None
    ) -> str:
        """读取已发布的模板并原样保留其中的变量;未指定版本或标签时取最新。"""
        selector = self._selector(version, label)
        payload = _json_object(
            self._authorized_request(_PROMPT_PATH, query={**selector, "promptKey": prompt_key}),
            _PROMPT_PATH,
        )
        if payload.get("code") != 0:
            raise NacosError("Nacos did not return a published Prompt")
        data = payload.get("data")
        template = data.get("template") if isinstance(data, dict) else None
        if not isinstance(template, str):
            raise NacosError("Nacos Prompt response is missing a template")
        return template

    @contextmanager
    def open_skill_registry(
        self, *skill_names: str, version: str | None = None, label: str | None = None
    ) -> Iterator[SkillRegistry]:
        """下载已发布的 Skill 包,并在上下文退出前保持解压后的文件可用。"""
        selector = self._selector(version, label)
        names = tuple(dict.fromkeys(skill_names))
        if not names:
            yield SkillRegistry(())
            return

        # 各 Skill 的下载复用缓存令牌(_access_token 内部只登录一次),
        # 并获得令牌被服务端拒绝时失效刷新重试的语义,与 load_prompt 行为一致。
        with TemporaryDirectory(prefix="harness-nacos-") as temporary:
            directories = []
            for index, name in enumerate(names):
                package = self._authorized_request(
                    _SKILL_PATH, query={**selector, "name": name}
                )
                directory = Path(temporary) / str(index)
                _extract_skill(package, directory, name)
                directories.append(directory)
            try:
                registry = SkillRegistry(directories)
            except SkillError as error:
                raise NacosError(f"Invalid Nacos Skill metadata: {error}") from error
            # ZIP 内元数据声明的 Skill 名称与顺序必须和请求完全一致。
            if tuple(skill.name for skill in registry.list_skills()) != names:
                raise NacosError(
                    "Nacos Skill ZIP metadata does not match the requested names"
                )
            yield registry

    def _selector(self, version: str | None, label: str | None) -> dict[str, str]:
        """构造带命名空间的查询参数;version 与 label 互斥。"""
        if version is not None and label is not None:
            raise ValueError("Choose either version or label for a Nacos resource")
        query = {"namespaceId": self._namespace_id}
        if version is not None:
            query["version"] = version
        if label is not None:
            query["label"] = label
        return query

    def _access_token(self) -> str:
        """返回缓存的访问令牌;过期或未登录时重新登录。"""
        with self._token_lock:
            if self._token is None or monotonic() >= self._token_expires_at:
                payload = _json_object(
                    self._request(
                        _LOGIN_PATH,
                        form={"username": self._username, "password": self._password},
                    ),
                    _LOGIN_PATH,
                )
                token = payload.get("accessToken")
                # 令牌要放进 Authorization 头,因此必须是无空白字符的可打印 ASCII。
                if (
                    not isinstance(token, str)
                    or not token
                    or not token.isascii()
                    or any(
                        not character.isprintable() or character.isspace()
                        for character in token
                    )
                ):
                    raise NacosError(
                        "Nacos login response is missing a valid access token"
                    )
                expires_in = payload.get("expiresIn")
                ttl = (
                    expires_in
                    if isinstance(expires_in, (int, float)) and expires_in > 0
                    else _DEFAULT_TOKEN_TTL_SECONDS
                )
                # 到期前提前刷新,避免边界时刻携带即将失效的令牌。
                self._token = token
                self._token_expires_at = monotonic() + max(
                    ttl - _TOKEN_REFRESH_MARGIN_SECONDS, 0.0
                )
            return self._token

    def _invalidate_token(self) -> None:
        """清空缓存的访问令牌，下一次请求会重新登录。"""
        with self._token_lock:
            self._token = None
            self._token_expires_at = 0.0

    def _authorized_request(self, path: str, *, query: dict[str, str]) -> bytes:
        """带缓存令牌请求资源;令牌被服务端拒绝时刷新一次重试。"""
        try:
            return self._request(path, query=query, token=self._access_token())
        except NacosHTTPError as error:
            if error.status_code not in {401, 403}:
                raise
            self._invalidate_token()
        return self._request(path, query=query, token=self._access_token())

    def _request(
        self,
        path: str,
        *,
        query: dict[str, str] | None = None,
        form: dict[str, str] | None = None,
        token: str | None = None,
    ) -> bytes:
        """发起 HTTP 请求并返回响应字节,统一处理超时、HTTP 错误与大小上限。"""
        url = self._base_url + path
        if query is not None:
            url += "?" + urlencode(query)
        headers = {
            "Accept": "application/zip" if path == _SKILL_PATH else "application/json"
        }
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if form is not None:
            data = urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        request = Request(url, data=data, headers=headers)
        try:
            # 禁止跟随重定向,防止请求被静默转发到其他地址。
            with build_opener(NoRedirects).open(
                request, timeout=self._timeout
            ) as response:
                # 多读一个字节,用于判断响应是否超出大小上限。
                payload = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            error.close()
            raise NacosHTTPError(
                f"Nacos {path} returned HTTP {error.code}", error.code
            ) from None
        except (OSError, HTTPException):
            raise NacosError(f"Could not reach Nacos {path}") from None
        if len(payload) > _MAX_RESPONSE_BYTES:
            raise NacosError(f"Nacos {path} response exceeds the size limit")
        return payload


def _json_object(response: bytes, path: str) -> dict[str, object]:
    """把响应字节解析为 JSON 对象,失败时抛出 NacosError。"""
    try:
        payload = json.loads(response)
    except ValueError:
        raise NacosError(f"Nacos {path} returned invalid JSON") from None
    if not isinstance(payload, dict):
        raise NacosError(f"Nacos {path} did not return a JSON object")
    return payload


def _extract_skill(package: bytes, directory: Path, name: str) -> None:
    """把 Skill ZIP 包安全地解压到目标目录,并做大小与路径安全校验。"""
    try:
        with ZipFile(io.BytesIO(package)) as archive:
            entries = archive.infolist()
            # 先检查条目数与总解压体积,防范 ZIP 炸弹。
            if (
                len(entries) > _MAX_SKILL_ENTRIES
                or sum(entry.file_size for entry in entries) > _MAX_SKILL_BYTES
            ):
                raise NacosError(f"Nacos Skill ZIP exceeds package limits for {name!r}")
            directory.mkdir()
            for entry in entries:
                raw_path = entry.orig_filename
                parts = PurePosixPath(raw_path).parts
                # 顶层目录必须与 Skill 同名;拒绝 ".."、反斜杠、NUL、冒号与符号链接。
                if (
                    not parts
                    or parts[0] != name
                    or ".." in parts
                    or any(character in raw_path for character in ("\\", "\0", ":"))
                    or stat.S_ISLNK(entry.external_attr >> 16)
                ):
                    raise NacosError(
                        f"Nacos Skill ZIP contains an unsafe path for {name!r}"
                    )
                target = directory.joinpath(*parts[1:])
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                # 以 "xb" 独占创建,避免重名条目互相覆盖。
                with archive.open(entry) as source, target.open("xb") as stream:
                    copyfileobj(source, stream)
            # 缺少 SKILL.md 的包不构成合法 Skill。
            if not (directory / "SKILL.md").is_file():
                raise NacosError(f"Nacos Skill ZIP is missing SKILL.md for {name!r}")
    except NacosError:
        raise
    except (
        BadZipFile,
        EOFError,
        OSError,
        RuntimeError,
        ValueError,
        ZlibError,
    ) as error:
        raise NacosError(f"Could not read Nacos Skill ZIP for {name!r}") from error
