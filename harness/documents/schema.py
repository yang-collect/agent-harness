"""文档流水线的 PostgreSQL 表、约束和索引。"""

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    Double,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    false,
    text,
    true,
)
from sqlalchemy.dialects.postgresql import TSVECTOR

metadata = MetaData()

# 当前轮次和活动发布版本分别推进。
documents = Table(
    "documents",
    metadata,
    Column("id", Text, primary_key=True),
    Column("scope", Text, nullable=False),
    Column("title", Text, nullable=False),
    Column("enabled", Boolean, nullable=False, server_default=true()),
    Column("latest_source_revision", Integer),
    Column("current_attempt", Text),
    Column("active_generation", Text),
    Column("external_key", Text),
    UniqueConstraint("scope", "external_key"),
)

sources = Table(
    "sources",
    metadata,
    Column("document_id", Text, ForeignKey("documents.id"), primary_key=True),
    Column("revision", Integer, primary_key=True),
    Column("kind", Text, nullable=False),
    Column("format", Text, nullable=False),
    Column("data", LargeBinary, nullable=False),
    Column("url", Text),
    Column("content_hash", Text, nullable=False),
)

attempts = Table(
    "attempts",
    metadata,
    Column("id", Text, primary_key=True),
    Column("document_id", Text, ForeignKey("documents.id"), nullable=False),
    Column("source_revision", Integer),
    Column("remote_source", Text),
    Column("effective_config", Text, nullable=False),
    Column("resolved_parser", Text),
    Column("status", Text, nullable=False),
    Column("stage", Text, nullable=False),
    Column("error", Text),
    Column("updated_at", Double, nullable=False),
    ForeignKeyConstraint(
        ["document_id", "source_revision"], ["sources.document_id", "sources.revision"]
    ),
)

requests = Table(
    "requests",
    metadata,
    Column("scope", Text, primary_key=True),
    Column("key", Text, primary_key=True),
    Column("request_hash", Text, nullable=False),
    Column("document_id", Text, ForeignKey("documents.id"), nullable=False),
    Column("attempt_id", Text, ForeignKey("attempts.id"), nullable=False),
    Column("status", Text, nullable=False),
)

tasks = Table(
    "tasks",
    metadata,
    Column("attempt_id", Text, ForeignKey("attempts.id"), primary_key=True),
    Column("key", Text, primary_key=True),
    Column("stage", Text, nullable=False),
    Column("state", Text, nullable=False, server_default="queued"),
    Column("payload", Text),
    Column("deliveries", Integer, nullable=False, server_default=text("0")),
    Column("lease_epoch", BigInteger, nullable=False, server_default=text("0")),
    Column("lease_until", Double),
    Column("next_run_at", Double, nullable=False),
    Column("error", Text),
    Column("result_ref", Text),
)

generations = Table(
    "generations",
    metadata,
    Column("id", Text, primary_key=True),
    Column("document_id", Text, ForeignKey("documents.id"), nullable=False),
    Column("attempt_id", Text, ForeignKey("attempts.id"), nullable=False),
    Column("source_revision", Integer, nullable=False),
    Column("lease_epoch", BigInteger, nullable=False),
    Column("markdown", Text, nullable=False),
    Column("metadata", Text, nullable=False),
    Column("index_ready", Boolean, nullable=False, server_default=false()),
    Column("published_at", Double),
    # 外部索引墓碑的登记时刻:保留期内重复外部删除迟到写入,到期移除墓碑行。
    Column("tombstoned_at", Double),
    Column("cleanup_at", Double, nullable=False, server_default=text("0")),
    ForeignKeyConstraint(
        ["document_id", "source_revision"], ["sources.document_id", "sources.revision"]
    ),
)

retired_index_generations = Table(
    "retired_index_generations",
    metadata,
    Column("generation", Text, ForeignKey("generations.id"), primary_key=True),
    Column("next_cleanup_at", Double, nullable=False),
    # 登记时刻:外部索引在此之后的保留期内重复删除迟到写入,到期即移除记录。
    Column("retired_at", Double, nullable=False),
)

chunks = Table(
    "chunks",
    metadata,
    Column("id", Text, primary_key=True),
    Column("generation", Text, ForeignKey("generations.id"), nullable=False),
    Column("kind", Text, nullable=False),
    Column("seq", Integer, nullable=False),
    Column("body", Text, nullable=False),
    # 写入时预计算:去除链接与码段后是否还有正文,供增值规划按列过滤,
    # 避免在发布/结算事务的文档锁窗口内逐块跑正则。
    Column("has_text", Boolean, nullable=False, server_default=false()),
    Column("span_start", Integer),
    Column("span_end", Integer),
    Column("heading_path", Text, nullable=False),
    Column("context_prefix", Text),
    Column("parent_id", Text),
    Column("previous_id", Text),
    Column("next_id", Text),
    Column("evidence", Text, nullable=False),
    Column("committed_at", Double),
    Column("index_ready", Boolean, nullable=False, server_default=false()),
    Column("task_key", Text),
    Column("lease_epoch", BigInteger),
)

assets = Table(
    "assets",
    metadata,
    Column("generation", Text, ForeignKey("generations.id"), primary_key=True),
    Column("key", Text, primary_key=True),
    Column("kind", Text, nullable=False),
    Column("media_type", Text, nullable=False),
    Column("data", LargeBinary, nullable=False),
    Column("location", Text, nullable=False),
    Column("seq", Integer, nullable=False),
    Column("position", Integer),
)

index_items = Table(
    "index_items",
    metadata,
    Column("id", Text, primary_key=True),
    Column("generation", Text, ForeignKey("generations.id"), nullable=False),
    Column("chunk_id", Text, nullable=False),
    Column("task_key", Text, nullable=False),
    Column("lease_epoch", BigInteger, nullable=False),
    Column("committed", Boolean, nullable=False, server_default=false()),
    # 外部索引墓碑的登记时刻:保留期内重复外部删除迟到写入,到期移除墓碑行。
    Column("tombstoned_at", Double),
    Column("cleanup_at", Double, nullable=False, server_default=text("0")),
)

lexical_items = Table(
    "lexical_items",
    metadata,
    Column(
        "id", Text, ForeignKey("index_items.id", ondelete="CASCADE"), primary_key=True
    ),
    Column("tokens", TSVECTOR, nullable=False),
)

task_outputs = Table(
    "task_outputs",
    metadata,
    Column("generation", Text, ForeignKey("generations.id"), primary_key=True),
    Column("task_key", Text, primary_key=True),
    Column("value", Text, nullable=False),
)

image_actions = Table(
    "image_actions",
    metadata,
    Column("attempt_id", Text, ForeignKey("attempts.id"), primary_key=True),
    Column("task_key", Text, primary_key=True),
    Column("action", Text, primary_key=True),
    Column("value", Text, nullable=False),
)

Index(
    "main_chunk_order",
    chunks.c.generation,
    chunks.c.kind,
    chunks.c.seq,
    unique=True,
    postgresql_where=chunks.c.task_key.is_(None),
)
Index(
    "committed_chunk_order",
    chunks.c.generation,
    chunks.c.kind,
    chunks.c.seq,
    unique=True,
    postgresql_where=chunks.c.committed_at.is_not(None),
)
Index("lexical_tokens", lexical_items.c.tokens, postgresql_using="gin")
Index("sources_hash", sources.c.format, sources.c.content_hash)
Index("documents_attempt", documents.c.current_attempt)
Index("tasks_due", tasks.c.state, tasks.c.next_run_at)
Index("tasks_expiring", tasks.c.state, tasks.c.lease_until)
Index("generations_attempt", generations.c.attempt_id)
Index(
    "retired_index_generations_due",
    retired_index_generations.c.next_cleanup_at,
    retired_index_generations.c.generation,
)
Index("chunks_generation", chunks.c.generation, chunks.c.committed_at, chunks.c.seq)
Index(
    "index_items_generation",
    index_items.c.generation,
    index_items.c.task_key,
    index_items.c.lease_epoch,
    index_items.c.committed,
)
