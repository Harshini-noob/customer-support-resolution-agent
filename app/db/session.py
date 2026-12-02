from collections.abc import Generator

from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings


def build_database_url() -> URL:
    """Build a SQLAlchemy URL using URL.create() without unsafe string interpolation."""
    if settings.DATABASE_URL is not None:
        parsed = make_url(settings.DATABASE_URL.get_secret_value())
        return URL.create(
            drivername=parsed.drivername or "postgresql+psycopg",
            username=parsed.username,
            password=parsed.password,
            host=parsed.host or settings.POSTGRES_HOST,
            port=parsed.port or settings.POSTGRES_PORT,
            database=parsed.database or settings.POSTGRES_DB,
        )

    return URL.create(
        drivername="postgresql+psycopg",
        username=settings.POSTGRES_USER,
        password=(
            settings.POSTGRES_PASSWORD.get_secret_value()
            if settings.POSTGRES_PASSWORD is not None
            else None
        ),
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        database=settings.POSTGRES_DB,
    )


engine = create_engine(
    build_database_url(),
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    pool_recycle=1800,
    connect_args={"connect_timeout": 2},
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session and ensure it is closed."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_connection() -> bool:
    """Verify PostgreSQL connectivity using SELECT 1 without leaking internals."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        return False
