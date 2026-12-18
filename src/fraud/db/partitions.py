"""Monthly partition management for the range-partitioned `transactions` table."""

from __future__ import annotations

from datetime import date

from sqlalchemy import Connection, text


def _month_start(d: date, offset: int = 0) -> date:
    idx = d.year * 12 + (d.month - 1) + offset
    return date(idx // 12, idx % 12 + 1, 1)


def ensure_partitions(conn: Connection, from_month: date, months_ahead: int) -> list[str]:
    """Create monthly partitions for `from_month` and `months_ahead` further months.

    `from_month` may be any day of the month. Idempotent (existing partitions are kept).
    Returns the partition names for the range. Bounds are UTC month boundaries.

    Limitation: Postgres refuses to create a partition whose range overlaps rows already in
    `transactions_default`; create partitions BEFORE inserting data for a month (the importer
    and tests do), or move those rows out of the default partition first.
    """
    names: list[str] = []
    for i in range(months_ahead + 1):
        start, end = _month_start(from_month, i), _month_start(from_month, i + 1)
        name = f"transactions_{start.year}_{start.month:02d}"
        conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {name} PARTITION OF transactions "
                f"FOR VALUES FROM ('{start.isoformat()} 00:00:00+00') "
                f"TO ('{end.isoformat()} 00:00:00+00')"
            )
        )
        names.append(name)
    return names
