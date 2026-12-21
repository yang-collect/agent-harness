"""Agent 装配期的同步资源准备:Prompt 解析与 Skill 注册表构建。

configured.py 专注定义解析与图装配;本模块负责把 YAML 里的
system_prompt/cloud_prompt 与 skills 配置落到可用的运行时资源上。
"""

from os import getenv
from pathlib import Path
from contextlib import ExitStack
from typing import TYPE_CHECKING

from harness.config import ConfigError, GlobalConfig, NacosEndpointConfig
from harness.community.nacosclient import NacosClient
from harness.skills import SkillError, SkillRegistry

if TYPE_CHECKING:
    from .configured import _Definition

__all__ = ["nacos_client", "prepare_resources", "resolve_prompt", "skill_registry"]


def prepare_resources(
    definition: "_Definition", settings: GlobalConfig, resources: ExitStack
) -> dict[Path, tuple[str | None, SkillRegistry | None]]:
    prepared = {}
    for item in definition.walk():
        if item.path not in prepared:
            prepared[item.path] = (
                resolve_prompt(item, settings),
                skill_registry(item, settings, resources),
            )
    return prepared


def resolve_prompt(definition: "_Definition", settings: GlobalConfig) -> str | None:
    config = definition.config
    prompt = config.system_prompt
    # 配置了云端提示词时从 Nacos 拉取;云端能力关闭则要求必须提供本地提示词。
    if config.cloud_prompt is not None:
        if settings.cloud.prompt.enabled:
            source = config.cloud_prompt
            client = nacos_client(settings.cloud.prompt)
            prompt = client.load_prompt(
                source.key, version=source.version, label=source.label
            )
            if not prompt.strip():
                raise ConfigError(
                    f"{definition.path}: cloud_prompt: empty remote template"
                )
        elif prompt is None:
            raise ConfigError(
                f"{definition.path}: cloud_prompt: set system_prompt when cloud prompts are disabled"
            )
    return prompt


def skill_registry(
    definition: "_Definition", settings: GlobalConfig, resources: ExitStack
) -> SkillRegistry | None:
    """合并本地与云端(Nacos)的 Skill 注册表;两者都未配置时返回 None。"""
    config = definition.config.skills
    remote = settings.cloud.skills
    registries = []
    if config.paths:
        try:
            local = SkillRegistry(
                definition.path.parent / Path(path).expanduser()
                for path in config.paths
            )
        except SkillError as error:
            raise ConfigError(f"{definition.path}: skills.paths: {error}") from error
        registries.append(local)
    if remote.enabled and config.cloud_names:
        client = nacos_client(remote)
        cloud = resources.enter_context(
            client.open_skill_registry(
                *config.cloud_names, version=config.version, label=config.label
            )
        )
        # 云端注册表置于最前,同名 Skill 优先采用云端版本。
        registries.insert(0, cloud)
    return SkillRegistry.merge(*registries) if registries else None


def nacos_client(endpoint: NacosEndpointConfig) -> NacosClient:
    """按云端配置创建 NacosClient,密码从指定环境变量读取。"""
    # 配置模型已保证这些字段非空,这里仅作防御性断言。
    assert endpoint.base_url and endpoint.username and endpoint.password_env
    password = getenv(endpoint.password_env)
    if not password or not password.strip():
        raise ConfigError(
            f"Nacos credential environment variable {endpoint.password_env!r} is unset or empty"
        )
    return NacosClient(
        endpoint.base_url,
        username=endpoint.username,
        password=password,
        namespace_id=endpoint.namespace_id,
        timeout=endpoint.timeout,
    )
