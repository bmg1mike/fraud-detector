from collections.abc import Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from fraud.config import Settings
from fraud.domain import Transaction


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        parts = Path(str(item.fspath)).parts
        if "integration" in parts and "tests" in parts:
            item.add_marker(pytest.mark.integration)
        elif "acceptance" in parts and "tests" in parts:
            item.add_marker(pytest.mark.acceptance)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url="postgresql+psycopg://x",
        redis_url="redis://localhost:6379/0",
        model_dir=tmp_path,
        home_currency="NGN",
    )


@pytest.fixture
def make_txn() -> Any:
    def _make(**kw: Any) -> Transaction:
        base: dict[str, Any] = {
            "transaction_id": "t1",
            "sender_account_id": "acc-1",
            "receiver_account_id": "acc-2",
            "amount": Decimal("100.00"),
            "currency": "NGN",
            "timestamp": datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
            "payment_type": "transfer",
        }
        base.update(kw)
        return Transaction(**base)

    return _make


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_ROLE_PASSWORD = "fraud_app_test_pw"


@pytest.fixture(scope="session")
def pg_engine() -> Iterator[Any]:
    """Real Postgres 16 (testcontainers), migrated to head; superuser engine. Session scope."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import create_engine
    from testcontainers.community.postgres import PostgresContainer

    from fraud.db.partitions import ensure_partitions

    with PostgresContainer("postgres:16", driver="psycopg") as pg:
        url = pg.get_connection_url()
        mp = pytest.MonkeyPatch()
        mp.setenv("FRAUD_APP_DB_PASSWORD", APP_ROLE_PASSWORD)
        cfg = Config(str(REPO_ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
        cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
        try:
            command.upgrade(cfg, "head")
        finally:
            mp.undo()  # restore the original environment
        engine = create_engine(url)
        # Tests use fixed 2026-2027 dates: create partitions BEFORE inserting rows.
        with engine.begin() as c:
            ensure_partitions(c, date(2025, 12, 1), 25)
        yield engine
        engine.dispose()


@pytest.fixture(scope="session")
def app_engine(pg_engine: Any) -> Iterator[Any]:
    """Engine connecting as the least-privilege `fraud_app` role."""
    from sqlalchemy import create_engine

    url = pg_engine.url.set(username="fraud_app", password=APP_ROLE_PASSWORD)
    engine = create_engine(url)
    yield engine
    engine.dispose()


@pytest.fixture
def conn(pg_engine: Any) -> Iterator[Any]:
    """Per-test connection on a clean DB (tables truncated before each test)."""
    with pg_engine.begin() as c:
        c.execute(
            text(
                "TRUNCATE transactions, transaction_ids, scoring_results, audit_log, "
                "fraud_labels RESTART IDENTITY"
            )
        )
    with pg_engine.connect() as c:
        yield c
        c.rollback()


@pytest.fixture(scope="session")
def redis_url() -> Iterator[str]:
    """Real Redis (testcontainers). Session scope."""
    from testcontainers.community.redis import RedisContainer

    with RedisContainer("redis:7") as rc:
        yield f"redis://{rc.get_container_host_ip()}:{rc.get_exposed_port(6379)}/0"


@pytest.fixture
def redis_client(redis_url: str, settings: Settings) -> Iterator[Any]:
    """Redis client (generous timeouts) on a flushed database."""
    from fraud.profiles.store import make_redis

    client = make_redis(redis_url, settings.model_copy(update={"redis_timeout_seconds": 2.0}))
    client.flushdb()
    yield client
    client.close()
