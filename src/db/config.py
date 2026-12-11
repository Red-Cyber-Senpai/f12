import os
import tempfile
from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def _default_sqlite_url() -> str:
    # Store local runtime SQLite DB on local SSD (outside SMB mount) to avoid locking/WAL issues.
    local_dir = Path(
        os.environ.get("F12_LOCAL_STATE_DIR", Path(tempfile.gettempdir()) / "f12_state")
    )
    local_dir.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{local_dir / 'f12_runtime.db'}"


DATABASE_URL = os.environ.get("DATABASE_URL") or _default_sqlite_url()

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=_connect_args,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    future=True,
)


def init_db() -> None:
    from src.db.models import Base

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
