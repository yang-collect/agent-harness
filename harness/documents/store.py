"""文档库的 SQLAlchemy 连接池与事务边界。"""

import json
from collections.abc import Iterator
from contextlib import contextmanager

from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import Connection, Engine, create_engine, func, inspect, select
from sqlalchemy.schema import CreateIndex, CreateSchema, CreateTable

from .schema import documents, metadata
from .types import Scope


def dump(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def scope_key(scope: Scope) -> str:
    return dump([scope.tenant, scope.knowledge_base])


def postgres_engine(dsn: str) -> Engine:
    if not isinstance(dsn, str) or not dsn.strip():
        raise ValueError("A PostgreSQL connection string is required")
    return create_engine(
        "postgresql+psycopg://",
        # 保留 libpq URI 和关键字连接串，包括本地 socket 与服务名。
        connect_args=conninfo_to_dict(dsn, connect_timeout=5),
        pool_size=10,
        max_overflow=0,
        pool_timeout=5,
        pool_pre_ping=True,
        isolation_level="READ COMMITTED",
        hide_parameters=True,
    )


class Store:
    def __init__(self, dsn: str, schema: str) -> None:
        if (
            not isinstance(schema, str)
            or not schema
            or len(schema.encode()) > 63
            or "\x00" in schema
        ):
            raise ValueError("Invalid PostgreSQL schema name")
        self.schema = schema
        self.engine = postgres_engine(dsn).execution_options(
            schema_translate_map={None: schema}
        )
        try:
            with self.engine.begin() as conn:
                # 多进程启动时串行初始化同一个 schema。
                self._lock(conn, f"harness:documents:schema:{schema}")
                if not inspect(conn).has_schema(schema):
                    conn.execute(CreateSchema(schema, if_not_exists=True))
                for table in metadata.sorted_tables:
                    conn.execute(CreateTable(table, if_not_exists=True))
                    for index in table.indexes:
                        conn.execute(CreateIndex(index, if_not_exists=True))
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self.engine.dispose()

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        with self.engine.connect() as conn:
            yield conn

    @contextmanager
    def transaction(self, *, write: bool = True) -> Iterator[Connection]:
        """写事务在行锁后读取最新提交，读事务共享同一查询快照。"""
        with self.connection() as conn:
            if not write:
                conn.execution_options(
                    isolation_level="REPEATABLE READ", postgresql_readonly=True
                )
            with conn.begin():
                yield conn

    @staticmethod
    def _lock(conn: Connection, key: str) -> None:
        conn.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))

    def lock_scope(self, conn: Connection, key: str) -> None:
        """串行化同一 schema 和范围内的提交、查重与重解析。"""
        self._lock(conn, f"harness:documents:scope:{self.schema}:{key}")


def lock_document(conn: Connection, scope: Scope, document_id: str) -> None:
    conn.execute(
        select(documents.c.id)
        .where(documents.c.scope == scope_key(scope), documents.c.id == document_id)
        .with_for_update()
    )
