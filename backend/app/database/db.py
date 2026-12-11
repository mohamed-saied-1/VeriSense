from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


_state: dict = {"engine": None, "factory": None}


def init_db(url: str) -> None:
    from .. import models  # noqa: F401  (register tables)
    kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    engine = create_engine(url, **kwargs)
    Base.metadata.create_all(engine)
    _state["engine"], _state["factory"] = engine, sessionmaker(bind=engine, expire_on_commit=False)


def session_factory():
    if _state["factory"] is None:
        raise RuntimeError("database not initialised")
    return _state["factory"]


def get_db():
    db = session_factory()()
    try:
        yield db
    finally:
        db.close()
