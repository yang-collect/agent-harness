"""文档库的 SQLAlchemy 连接池与事务边界。"""

from collections.abc import Iterator
from contextlib import contextmanager

from psycopg.conninfo import conninfo_to_dict
from sqlalchemy import (
    Connection,
    Engine,
    create_engine,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.schema import CreateIndex, CreateSchema, CreateTable

from .schema import documents, generations, index_items, metadata
from .types import Scope, scope_key


def _quote_identifier(name: str) -> str:
    """SQL 标识符安全引用;schema 名在入口已做长度与字符校验。"""
    return '"' + name.replace('"', '""') + '"'


def postgres_engine(dsn: str) -> Engine:
    """按 DSN 创建文档库的 SQLAlchemy 引擎，连接串缺失时报错。

    连接串交由 libpq 解析以兼容 URI 与关键字形式，池大小固定、
    借出前预检连接，隔离级别为 READ COMMITTED。
    """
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
        """校验 schema 名并创建引擎，在咨询锁保护下幂等初始化库表。

        建表建索引均可重复执行，并为既有部署补齐墓碑时刻列；
        初始化中途失败时释放连接池再抛出。
        """
        if (
            not isinstance(schema, str)
            or not schema
            # PostgreSQL 标识符最长 63 字节(NAMEDATALEN-1),按字节而非字符校验。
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
                # 既有部署的增量迁移:外部索引墓碑的登记时刻列。
                # CreateTable(if_not_exists) 只补缺失的表,不补已有表的新列,
                # 因此这里以幂等 DDL 补齐;多进程并发初始化由上方咨询锁串行化。
                for table in (generations, index_items):
                    conn.execute(
                        text(
                            f"ALTER TABLE IF EXISTS {_quote_identifier(self.schema)}.{_quote_identifier(table.name)} "
                            "ADD COLUMN IF NOT EXISTS tombstoned_at DOUBLE PRECISION"
                        )
                    )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """释放底层连接池。"""
        self.engine.dispose()

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        """从池中借出一条连接，退出时归还。"""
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
        """对给定键加事务级咨询锁，事务结束时自动释放。"""
        conn.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))

    def lock_scope(self, conn: Connection, key: str) -> None:
        """串行化同一 schema 和范围内的提交、查重与重解析。"""
        self._lock(conn, f"harness:documents:scope:{self.schema}:{key}")

    @staticmethod
    def lock_document(conn: Connection, scope: Scope, document_id: str) -> None:
        """对文档元数据行加行锁，串行化同一文档的并发提交。"""
        conn.execute(
            select(documents.c.id)
            .where(documents.c.scope == scope_key(scope), documents.c.id == document_id)
            .with_for_update()
        )
