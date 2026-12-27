"""Database engine/session helpers and bulk-load utilities."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.data.schema import Base
from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("db")

_ENGINE: Engine | None = None


def get_engine(url: str | None = None, echo: bool = False) -> Engine:
    global _ENGINE
    if url is None and _ENGINE is not None:
        return _ENGINE
    target = url or settings.sqlalchemy_url()
    kwargs = {"echo": echo, "future": True}
    if target.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(target, **kwargs)
    if target.startswith("sqlite"):
        from sqlalchemy import event

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _rec):  # pragma: no cover - driver hook
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA temp_store=MEMORY")
            cur.close()

    if url is None:
        _ENGINE = engine
    return engine


def init_db(engine: Engine | None = None, drop: bool = False) -> Engine:
    engine = engine or get_engine()
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    log.info("database ready: %s", engine.url)
    return engine


@contextmanager
def session_scope() -> Iterator[Session]:
    engine = get_engine()
    factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def load_dataframe(df: pd.DataFrame, table: str, engine: Engine | None = None, if_exists: str = "append") -> int:
    engine = engine or get_engine()
    df.to_sql(table, engine, if_exists=if_exists, index=False, chunksize=2000, method="multi")
    return len(df)


def table_counts(engine: Engine | None = None) -> dict[str, int]:
    engine = engine or get_engine()
    insp = inspect(engine)
    out = {}
    with engine.connect() as conn:
        for t in insp.get_table_names():
            if t.startswith("sqlite_"):
                continue
            out[t] = int(conn.execute(text(f'SELECT COUNT(*) FROM "{t}"')).scalar() or 0)
    return out


def read_sql(query: str, params: dict | None = None) -> pd.DataFrame:
    return pd.read_sql(text(query), get_engine(), params=params or {})
