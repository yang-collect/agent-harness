"""可离线使用的 PostgreSQL 索引。"""

import re
from collections.abc import Iterable, Iterator, Sequence

from sqlalchemy import (
    Connection,
    Text,
    and_,
    any_,
    bindparam,
    cast,
    func,
    literal,
    select,
    true,
)
from sqlalchemy.dialects.postgresql import ARRAY, REGCONFIG, insert

from .schema import chunks, documents, generations, index_items, lexical_items
from .store import Store
from .types import IndexItem, Scope, scope_key

_CJK = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af\u3040-\u30ff\uac00-\ud7af]")
_TERMS = re.compile(
    r"[\u3400-\u9fff\U00020000-\U000323af\u3040-\u30ff\uac00-\ud7af]+|(?:(?![\u3400-\u9fff\U00020000-\U000323af\u3040-\u30ff\uac00-\ud7af])[^\W_])+"
)
_REGCONFIG = cast(literal("pg_catalog.simple"), REGCONFIG)
_ENTRY_ROWS = (
    index_items.join(
        chunks,
        and_(
            chunks.c.id == index_items.c.chunk_id,
            chunks.c.generation == index_items.c.generation,
        ),
    )
    .join(generations, generations.c.id == chunks.c.generation)
    .join(documents, documents.c.id == generations.c.document_id)
)


def _visible_entries():
    return (
        documents.c.active_generation == chunks.c.generation,
        documents.c.enabled,
        index_items.c.committed,
        chunks.c.committed_at.is_not(None),
        chunks.c.index_ready,
    )


def visible_index_entries(conn: Connection, scope: Scope, ids: Sequence[str]) -> dict:
    """批量将外部索引的候选 ID 映射到当前可见块。"""
    rows = conn.execute(
        select(index_items.c.id, chunks.c.id.label("chunk_id"), chunks.c.parent_id)
        .select_from(_ENTRY_ROWS)
        .where(
            documents.c.scope == scope_key(scope),
            index_items.c.id.in_(ids),
            *_visible_entries(),
        )
    )
    return {entry_id: (chunk_id, parent_id) for entry_id, chunk_id, parent_id in rows}


def delete_index_generations(conn: Connection, generations: Sequence[str]) -> None:
    """删除本地索引映射，全文词项由外键级联清理。"""
    conn.execute(index_items.delete().where(index_items.c.generation.in_(generations)))


def _terms(text: str) -> Iterator[str]:
    for match in _TERMS.finditer(text.casefold()):
        term = match[0]
        if _CJK.match(term):
            yield from term
            yield from (term[i : i + 2] for i in range(len(term) - 1))
        else:
            for start in range(0, len(term), 500):
                yield term[start : start + 500]


class PostgresIndex:
    """基于 TSVECTOR 和 GIN 的默认全文索引。"""

    # 同时约束词项和极长的单词，限制发往全文索引的文本大小。
    max_tokens = 7500
    # 与文档库同库:退役版本在同一事务内清理。子类若把数据镜像到数据库
    # 之外的副本,必须显式声明 external_state = True 才走外部清理路径。
    external_state = False

    def __init__(self, store: Store) -> None:
        self.store = store

    def count_tokens(self, text: str) -> int:
        return max(len(text), sum(1 for _ in _terms(text)))

    def check_quota(self, scope: Scope, items: Sequence[IndexItem]) -> None:
        pass

    def upsert(self, items: Sequence[IndexItem]) -> None:
        if not items:
            return
        # 先锁定元数据行，防止与回收器并发写入已失效的索引项。
        source = (
            select(
                index_items.c.id,
                func.to_tsvector(_REGCONFIG, bindparam("content", type_=Text)),
            )
            .where(index_items.c.id == bindparam("item_id"))
            .with_for_update(read=True, key_share=True)
        )
        statement = insert(lexical_items).from_select(["id", "tokens"], source)
        with self.store.transaction() as conn:
            conn.execute(
                statement.on_conflict_do_update(
                    index_elements=[lexical_items.c.id],
                    set_={"tokens": statement.excluded.tokens},
                ),
                [
                    {"content": " ".join(_terms(item.text)), "item_id": item.id}
                    for item in items
                ],
            )

    def verify(self, ids: Sequence[str]) -> bool:
        with self.store.connection() as conn:
            total = conn.scalar(
                select(func.count())
                .select_from(lexical_items)
                .where(lexical_items.c.id == any_(literal(list(ids), ARRAY(Text))))
            )
            return total == len(ids)

    def delete(self, ids: Sequence[str]) -> None:
        with self.store.transaction() as conn:
            conn.execute(
                lexical_items.delete().where(
                    lexical_items.c.id == any_(literal(list(ids), ARRAY(Text)))
                )
            )

    def delete_generation(self, generation: str) -> None:
        with self.store.transaction() as conn:
            conn.execute(
                lexical_items.delete().where(
                    lexical_items.c.id == index_items.c.id,
                    index_items.c.generation == generation,
                )
            )

    def candidates(
        self,
        scope: Scope,
        query: str,
    ) -> Iterable[tuple[str, float]]:
        ranked = self._ranked(scope, query)
        if ranked is None:
            return
        statement, score = ranked
        with (
            self.store.connection() as conn,
            conn.execute(
                statement.with_only_columns(index_items.c.id, score).order_by(
                    score.desc(), index_items.c.chunk_id, index_items.c.id
                )
            ) as rows,
        ):
            yield from ((item_id, rank) for item_id, rank in rows)

    def search(self, conn: Connection, scope: Scope, query: str, k: int) -> list[dict]:
        """在同一个快照内过滤、聚合和排序。"""
        ranked = self._ranked(scope, query)
        if ranked is None:
            return []
        statement, score = ranked
        best = func.max(score).label("score")
        rows = conn.execute(
            statement.with_only_columns(
                chunks.c.id.label("chunk_id"), best, chunks.c.parent_id
            )
            .where(*_visible_entries())
            .group_by(chunks.c.id, chunks.c.parent_id)
            .order_by(best.desc(), chunks.c.id)
            .limit(k)
        ).mappings()
        return [dict(row) for row in rows]

    @staticmethod
    def _ranked(scope: Scope, query: str):
        terms = list(dict.fromkeys(_terms(query[:1024])))[:128]
        if not terms:
            return
        # 词项来自分词器，使用 OR 组合后以参数传给全文查询解析器。
        expression = " | ".join(terms)
        tsquery = (
            func.to_tsquery(_REGCONFIG, expression)
            .table_valued("query")
            .render_derived()
        )
        score = func.ts_rank(lexical_items.c.tokens, tsquery.c.query).label("score")
        statement = (
            select()
            .select_from(_ENTRY_ROWS.join(lexical_items).join(tsquery, true()))
            .where(
                documents.c.scope == scope_key(scope),
                lexical_items.c.tokens.bool_op("@@")(tsquery.c.query),
            )
        )
        return statement, score
