"""发布块的原文顺序及图片块与来源资源的关联。"""

from sqlalchemy import and_, func, literal

from .schema import assets, chunks

chunks_with_assets = chunks.outerjoin(
    assets,
    and_(
        assets.c.generation == chunks.c.generation,
        chunks.c.task_key == literal("image/").concat(assets.c.key),
    ),
)


def reading_order() -> tuple:
    return (
        func.coalesce(chunks.c.span_start, assets.c.position).nulls_last(),
        assets.c.seq.nulls_last(),
        chunks.c.kind,
        chunks.c.seq,
        chunks.c.id,
    )
