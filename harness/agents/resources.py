"""Agent 装配期的同步资源准备:Prompt 解析与 Skill 注册表构建。

configured.py 专注定义解析与图装配;本模块负责把 YAML 里的
system_prompt/cloud_prompt 与 skills 配置落到可用的运行时资源上。
"""

from contextlib import ExitStack
from os import getenv
from pathlib import Path
from typing import TYPE_CHECKING

from harness.community.nacosclient import NacosClient
from harness.config import ConfigError, GlobalConfig, NacosEndpointConfig
from harness.skills import SkillError, SkillRegistry

if TYPE_CHECKING:
    from .definition import Definition

__all__ = ["nacos_client", "prepare_resources", "resolve_prompt", "skill_registry"]


def prepare_resources(
    definition: "Definition", settings: GlobalConfig, resources: ExitStack
) -> dict[Path, tuple[str | None, SkillRegistry | None]]:
    """为定义树中的每个 Agent 准备系统提示词与 Skill 注册表，按文件路径缓存。

    遍历定义树，对每个尚未处理的定义解析 Prompt 并构建注册表；clients 与
    prompts 缓存整棵树共享，同一云端 endpoint 只建一次 NacosClient，同一
    云端 Prompt 只拉取一次。返回 path 到 (prompt, registry) 二元组的映射。
    """
    # 单次装配内复用:同一云端 endpoint 共享 NacosClient,同一云端 prompt 只拉取一次。
    clients: dict[tuple, NacosClient] = {}
    prompts: dict[tuple, str] = {}
    prepared = {}
    for item in definition.walk():
        if item.path not in prepared:
            prepared[item.path] = (
                resolve_prompt(item, settings, clients=clients, prompts=prompts),
                skill_registry(item, settings, resources, clients=clients),
            )
    return prepared


def resolve_prompt(
    definition: "Definition",
    settings: GlobalConfig,
    clients: dict | None = None,
    prompts: dict | None = None,
) -> str | None:
    """解析定义最终生效的系统提示词；配置了云端提示词时从 Nacos 拉取。

    云端能力开启时按 (key, version, label) 缓存拉取结果，空模板抛出
    ConfigError；云端能力关闭且未提供本地 system_prompt 时同样报错。
    两者都未配置时返回 None。
    """
    config = definition.config
    prompt = config.system_prompt
    # 配置了云端提示词时从 Nacos 拉取;云端能力关闭则要求必须提供本地提示词。
    if config.cloud_prompt is not None:
        if settings.cloud.prompt.enabled:
            source = config.cloud_prompt
            cache = prompts if prompts is not None else {}
            cache_key = (source.key, source.version, source.label)
            if cache_key not in cache:
                client = _shared_client(settings.cloud.prompt, clients)
                cache[cache_key] = client.load_prompt(
                    source.key, version=source.version, label=source.label
                )
            prompt = cache[cache_key]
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
    definition: "Definition",
    settings: GlobalConfig,
    resources: ExitStack,
    clients: dict | None = None,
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
        client = _shared_client(remote, clients)
        cloud = resources.enter_context(
            client.open_skill_registry(
                *config.cloud_names, version=config.version, label=config.label
            )
        )
        # 云端注册表置于最前,同名 Skill 优先采用云端版本。
        registries.insert(0, cloud)
    return SkillRegistry.merge(*registries) if registries else None


def _shared_client(
    endpoint: NacosEndpointConfig, clients: dict | None
) -> NacosClient:
    """单次装配内按 endpoint 配置复用 NacosClient;未传缓存时直接创建。

    endpoint 配置整体(主机/凭据/命名空间/超时)构成复用键,不同凭据不得共享
    实例;NacosClient 除令牌缓存外无可变状态,跨定义复用是安全的。
    """
    if clients is None:
        return nacos_client(endpoint)
    key = (
        endpoint.base_url,
        endpoint.username,
        endpoint.password_env,
        endpoint.namespace_id,
        endpoint.timeout,
    )
    if key not in clients:
        clients[key] = nacos_client(endpoint)
    return clients[key]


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
