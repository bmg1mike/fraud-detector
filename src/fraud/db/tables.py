"""SQLAlchemy Core table definitions mirroring the migrations (the migrations are authoritative)."""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    Numeric,
    Table,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()

_TS = DateTime(timezone=True)

transaction_ids = Table(
    "transaction_ids",
    metadata,
    Column("transaction_id", Text, primary_key=True),
    Column("timestamp", _TS, nullable=False),
    Column("payload_hash", Text, nullable=False),
)

transactions = Table(
    "transactions",
    metadata,
    Column("transaction_id", Text, primary_key=True),
    Column("sender_account_id", Text, nullable=False),
    Column("receiver_account_id", Text, nullable=False),
    Column("amount", Numeric(18, 2), nullable=False),
    Column("currency", Text, nullable=False),
    Column("timestamp", _TS, primary_key=True),
    Column("payment_type", Text, nullable=False),
    Column("channel", Text),
    Column("sender_account_opened_at", _TS),
    Column("received_at", _TS, nullable=False, server_default=text("now()")),
    Column("caller_id", Text, nullable=False),
    Column("scored", Boolean, nullable=False),
    Column("blocked", Boolean, nullable=False, server_default=text("false")),
    Column("profile_applied", Boolean, nullable=False, server_default=text("false")),
    Column("outcome", Text),
    Column("outcome_at", _TS),
    Column("spend_removed", Boolean, nullable=False, server_default=text("false")),
    Index("ix_transactions_sender_ts", "sender_account_id", "timestamp"),
    Index("ix_transactions_transaction_id", "transaction_id"),
    Index(
        "ix_transactions_unapplied",
        "received_at",
        postgresql_where=text("profile_applied = false"),
    ),
    # migration 0004: the reconcile spend-removal sweep (repo.list_unremoved_spend)
    Index(
        "ix_transactions_unremoved_spend",
        "outcome_at",
        postgresql_where=text(
            "outcome IN ('declined', 'abandoned') AND NOT spend_removed AND NOT blocked"
        ),
    ),
    postgresql_partition_by="RANGE (timestamp)",
)

scoring_results = Table(
    "scoring_results",
    metadata,
    Column("transaction_id", Text, primary_key=True),
    Column("score", Integer, nullable=False),
    Column("decision", Text, nullable=False),
    Column("decision_source", Text, nullable=False),
    Column("reasons", JSONB, nullable=False),
    Column("model_version", Text, nullable=False),
    Column("rules_version", Text, nullable=False),
    Column("thresholds", JSONB),
    Column("shadow_model_version", Text),
    Column("shadow_score", Integer),
    Column("latency_ms", Float, nullable=False),
    Column("scored_at", _TS, nullable=False),
    # migration 0003: the shadow comparison window (`fraud models compare`)
    Index("ix_scoring_results_scored_at_brin", "scored_at", postgresql_using="brin"),
    Index(
        "ix_scoring_results_shadow",
        "shadow_model_version",
        "scored_at",
        postgresql_where=text("shadow_model_version IS NOT NULL"),
    ),
)

audit_log = Table(
    "audit_log",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("kind", Text, nullable=False),
    Column("entity_id", Text, nullable=False),
    Column("payload", JSONB, nullable=False),
    Column("content_hash", Text, nullable=False),
    Column("created_at", _TS, nullable=False, server_default=text("now()")),
)

fraud_labels = Table(
    "fraud_labels",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("transaction_id", Text, nullable=False),
    Column("label", Text, nullable=False),
    Column("reported_by", Text, nullable=False),
    Column("reported_at", _TS, nullable=False),
    Column("note", Text),
)

runtime_config_versions = Table(
    "runtime_config_versions",
    metadata,
    Column("config_version", Integer, primary_key=True, autoincrement=True),
    Column("payload", JSONB, nullable=False),
    Column("changed_by", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("created_at", _TS, nullable=False, server_default=text("now()")),
)

model_registry = Table(
    "model_registry",
    metadata,
    Column("model_version", Text, primary_key=True),
    Column("status", Text, nullable=False),
    Column("feature_set_version", Text, nullable=False),
    Column("data_source", Text, nullable=False),
    Column("data_from", _TS),
    Column("data_to", _TS),
    Column("metrics", JSONB),
    Column("thresholds", JSONB),
    Column("artifact_path", Text, nullable=False),
    Column("created_at", _TS, nullable=False, server_default=text("now()")),
    Column("shadow_since", _TS),
    Column("approved_by", Text),
    Column("approved_at", _TS),
    Column("activated_at", _TS),
)

api_callers = Table(
    "api_callers",
    metadata,
    Column("caller_id", Text, primary_key=True),
    Column("key_hash", Text, nullable=False, unique=True),
    Column("rate_limit_per_sec", Integer, nullable=False),
    Column("active", Boolean, nullable=False, server_default=text("true")),
    Column("created_at", _TS, nullable=False, server_default=text("now()")),
)
