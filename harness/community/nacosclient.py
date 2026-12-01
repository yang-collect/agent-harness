"""Read published Prompts and Skills from the Nacos AI Registry."""

import io
import json
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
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
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024
_MAX_SKILL_BYTES = 50 * 1024 * 1024
_MAX_SKILL_ENTRIES = 500


class NacosError(RuntimeError):
    """Nacos authentication or resource loading failed."""


class NacosClient:
    """A read-only client for the Nacos HTTP API, including its configured context path."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str,
        password: str,
        namespace_id: str = "public",
        timeout: float = 10.0,
    ) -> None:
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

    def load_prompt(
        self, prompt_key: str, *, version: str | None = None, label: str | None = None
    ) -> str:
        """Read the published template with its variables intact. Defaults to latest."""
        selector = self._selector(version, label)
        response = self._request(
            _PROMPT_PATH,
            query={**selector, "promptKey": prompt_key},
            token=self._login(),
        )
        payload = _json_object(response, _PROMPT_PATH)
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
        """Download published packages and keep their files available until context exit."""
        selector = self._selector(version, label)
        names = tuple(dict.fromkeys(skill_names))
        if not names:
            yield SkillRegistry(())
            return

        token = self._login()
        with TemporaryDirectory(prefix="harness-nacos-") as temporary:
            directories = []
            for index, name in enumerate(names):
                package = self._request(
                    _SKILL_PATH, query={**selector, "name": name}, token=token
                )
                directory = Path(temporary) / str(index)
                _extract_skill(package, directory, name)
                directories.append(directory)
            try:
                registry = SkillRegistry(directories)
            except SkillError as error:
                raise NacosError(f"Invalid Nacos Skill metadata: {error}") from error
            if tuple(skill.name for skill in registry.list_skills()) != names:
                raise NacosError(
                    "Nacos Skill ZIP metadata does not match the requested names"
                )
            yield registry

    def _selector(self, version: str | None, label: str | None) -> dict[str, str]:
        if version is not None and label is not None:
            raise ValueError("Choose either version or label for a Nacos resource")
        query = {"namespaceId": self._namespace_id}
        if version is not None:
            query["version"] = version
        if label is not None:
            query["label"] = label
        return query

    def _login(self) -> str:
        response = self._request(
            _LOGIN_PATH, form={"username": self._username, "password": self._password}
        )
        token = _json_object(response, _LOGIN_PATH).get("accessToken")
        if (
            not isinstance(token, str)
            or not token
            or not token.isascii()
            or any(
                not character.isprintable() or character.isspace()
                for character in token
            )
        ):
            raise NacosError("Nacos login response is missing a valid access token")
        return token

    def _request(
        self,
        path: str,
        *,
        query: dict[str, str] | None = None,
        form: dict[str, str] | None = None,
        token: str | None = None,
    ) -> bytes:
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
            with build_opener(NoRedirects).open(
                request, timeout=self._timeout
            ) as response:
                payload = response.read(_MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            error.close()
            raise NacosError(f"Nacos {path} returned HTTP {error.code}") from None
        except (OSError, HTTPException):
            raise NacosError(f"Could not reach Nacos {path}") from None
        if len(payload) > _MAX_RESPONSE_BYTES:
            raise NacosError(f"Nacos {path} response exceeds the size limit")
        return payload


def _json_object(response: bytes, path: str) -> dict[str, object]:
    try:
        payload = json.loads(response)
    except ValueError:
        raise NacosError(f"Nacos {path} returned invalid JSON") from None
    if not isinstance(payload, dict):
        raise NacosError(f"Nacos {path} did not return a JSON object")
    return payload


def _extract_skill(package: bytes, directory: Path, name: str) -> None:
    try:
        with ZipFile(io.BytesIO(package)) as archive:
            entries = archive.infolist()
            if (
                len(entries) > _MAX_SKILL_ENTRIES
                or sum(entry.file_size for entry in entries) > _MAX_SKILL_BYTES
            ):
                raise NacosError(f"Nacos Skill ZIP exceeds package limits for {name!r}")
            directory.mkdir()
            for entry in entries:
                raw_path = entry.orig_filename
                parts = PurePosixPath(raw_path).parts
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
                with archive.open(entry) as source, target.open("xb") as stream:
                    copyfileobj(source, stream)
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
