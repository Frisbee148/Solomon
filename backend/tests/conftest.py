import os
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://solomon:solomon@localhost:5434/solomon",
)


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    manager = DatabaseManager(TEST_DATABASE_URL)
    async with manager.engine.connect() as connection:
        transaction = await connection.begin()
        session = AsyncSession(
            bind=connection,
            expire_on_commit=False,
            join_transaction_mode="create_savepoint",
        )

        @event.listens_for(session.sync_session, "after_transaction_end")
        def restart_savepoint(sync_session, trans) -> None:
            if trans.nested and not trans._parent.nested:
                sync_session.begin_nested()

        try:
            yield session
        finally:
            await session.close()
            if transaction.is_active:
                await transaction.rollback()
    await manager.close()
