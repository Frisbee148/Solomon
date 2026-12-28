from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import SystemState

CORPUS_VERSION_KEY = "corpus_version"


class CorpusStateRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_corpus_version(self) -> int:
        result = await self._session.execute(
            select(SystemState.int_value).where(SystemState.key == CORPUS_VERSION_KEY)
        )
        value = result.scalar_one_or_none()
        return int(value) if value is not None else 0

    async def bump_corpus_version(self) -> int:
        stmt = (
            insert(SystemState)
            .values(key=CORPUS_VERSION_KEY, int_value=1)
            .on_conflict_do_update(
                index_elements=[SystemState.key],
                set_={
                    "int_value": SystemState.int_value + 1,
                    "updated_at": func.now(),
                },
            )
            .returning(SystemState.int_value)
        )
        result = await self._session.execute(stmt)
        await self._session.flush()
        return int(result.scalar_one())
