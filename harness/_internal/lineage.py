"""还原 LangChain 回调树中的委派谱系,统一供用量归属与遥测判定。

LangChain 回调自带 parent_run_id,但"某条 chain 是否是被委派的子 Agent"
需要跨回调判定:先记录工具运行的 ID 与其携带的 subagent 标记,再在其下
匹配标记不同的 chain。用量归属(TokenUsageCallbackHandler)与遥测
(ExecutionTelemetry)曾各自维护判定,条件已出现漂移,统一收口在本类。
"""

from threading import Lock
from uuid import UUID

from . import SUBAGENT_RUN_METADATA_KEY

__all__ = ["DelegationLineage"]


def _scope(metadata: dict | None) -> str | None:
    """读取回调 metadata 中的 subagent 标记;空值归一为 None。"""
    value = (metadata or {}).get(SUBAGENT_RUN_METADATA_KEY)
    return value if isinstance(value, str) and value else None


class DelegationLineage:
    """跟踪回调树中工具运行与 subagent 标记,判定委派与工具内执行。

    - 委派链:父回调是工具运行,且 chain 自身带不同的 subagent 标记;
    - 工具内执行:父回调已属于某次工具自身执行(标记一致,通常同为空),
      其下的模型调用按"tool"归属。
    """

    def __init__(self) -> None:
        """初始化锁，并建立空的工具运行 ID 集合与作用域映射。"""
        self._lock = Lock()
        self._tool_runs: set[UUID] = set()
        self._scopes: dict[UUID, str | None] = {}

    def tool_started(self, run_id: UUID, metadata: dict | None) -> None:
        """登记一次工具运行及其 subagent 标记。"""
        with self._lock:
            self._tool_runs.add(run_id)
            self._scopes[run_id] = _scope(metadata)

    def chain_started(
        self, run_id: UUID, parent_run_id: UUID | None, metadata: dict | None
    ) -> bool:
        """登记 chain 的谱系;返回它是否为一次委派的子 Agent 链。"""
        with self._lock:
            scope = _scope(metadata)
            if parent_run_id in self._scopes and self._scopes[parent_run_id] == scope:
                # 工具自身执行的延续(标记一致,通常同为空):沿用同一作用域。
                self._scopes[run_id] = scope
                return False
            return parent_run_id in self._tool_runs

    def finished(self, run_id: UUID) -> None:
        """回调收尾时移除谱系记录。"""
        with self._lock:
            self._scopes.pop(run_id, None)
            self._tool_runs.discard(run_id)

    def discard_all(self) -> None:
        """丢弃全部谱系记录,供执行取消后的兜底清理使用。"""
        with self._lock:
            self._scopes.clear()
            self._tool_runs.clear()

    def owns(self, run_id: UUID) -> bool:
        """该 run 是否属于某次工具自身的执行(工具或其延续链)。"""
        with self._lock:
            return run_id in self._scopes
