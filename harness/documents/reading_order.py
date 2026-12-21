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
    """返回结果集的排序键，按原文位置排布发布块并保证次序稳定。

    优先按块起点或关联资源位置升序，空值排在最后，再以块类型、
    块内序号与块 ID 兜底，避免同位内容的顺序抖动。
    """
    return (
        func.coalesce(chunks.c.span_start, assets.c.position).nulls_last(),
        assets.c.seq.nulls_last(),
        chunks.c.kind,
        chunks.c.seq,
        chunks.c.id,
    )
