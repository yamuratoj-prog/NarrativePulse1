"""Подключение SQLAlchemy 2.0 (async) и встроенный версионный мигратор схемы."""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


def make_engine(url: str) -> AsyncEngine:
    kwargs: dict = {}
    if url.startswith("sqlite"):
        if ":memory:" in url:
            kwargs = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        else:
            path = url.split("///", 1)[-1]
            Path(path).parent.mkdir(parents=True, exist_ok=True)
    return create_async_engine(url, **kwargs)


def make_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def _m001_initial(conn: AsyncConnection) -> None:
    from app.storage import models  # noqa: F401  (регистрация моделей)

    await conn.run_sync(Base.metadata.create_all)


async def _m002_indexes(conn: AsyncConnection) -> None:
    await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_issues_doc ON issues (document_id)"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_feedback_author ON feedback (author_id, created_at)"))
    await conn.execute(text("CREATE INDEX IF NOT EXISTS ix_snapshots_author ON model_snapshots (author_id, version)"))


MIGRATIONS: list[tuple[int, str, Callable[[AsyncConnection], Awaitable[None]]]] = [
    (1, "initial_schema", _m001_initial),
    (2, "indexes", _m002_indexes),
]


async def migrate(engine: AsyncEngine) -> list[int]:
    """Применяет непримёненные миграции по порядку; возвращает список применённых версий."""
    applied: list[int] = []
    async with engine.begin() as conn:
        await conn.execute(text(
            "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name VARCHAR(100) NOT NULL)"))
        done = {r[0] for r in (await conn.execute(text("SELECT version FROM schema_migrations"))).all()}
        for version, name, fn in MIGRATIONS:
            if version in done:
                continue
            await fn(conn)
            await conn.execute(text("INSERT INTO schema_migrations (version, name) VALUES (:v, :n)"),
                               {"v": version, "n": name})
            applied.append(version)
    return applied


async def session_dependency(factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        yield session
