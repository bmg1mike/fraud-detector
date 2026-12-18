"""initial schema

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

from alembic import op
from sqlalchemy import text

from fraud.db.partitions import ensure_partitions

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES = """
CREATE TABLE transaction_ids (
    transaction_id text PRIMARY KEY,
    timestamp timestamptz NOT NULL,
    payload_hash text NOT NULL
);

CREATE TABLE transactions (
    transaction_id text NOT NULL,
    sender_account_id text NOT NULL,
    receiver_account_id text NOT NULL,
    amount numeric(18,2) NOT NULL,
    currency text NOT NULL,
    timestamp timestamptz NOT NULL,
    payment_type text NOT NULL,
    channel text,
    sender_account_opened_at timestamptz,
    received_at timestamptz NOT NULL DEFAULT now(),
    caller_id text NOT NULL,
    scored boolean NOT NULL,
    blocked boolean NOT NULL DEFAULT false,
    profile_applied boolean NOT NULL DEFAULT false,
    outcome text,
    outcome_at timestamptz,
    PRIMARY KEY (transaction_id, timestamp)
) PARTITION BY RANGE (timestamp);

CREATE TABLE transactions_default PARTITION OF transactions DEFAULT;

CREATE INDEX ix_transactions_sender_ts ON transactions (sender_account_id, timestamp);
CREATE INDEX ix_transactions_transaction_id ON transactions (transaction_id);
CREATE INDEX ix_transactions_unapplied ON transactions (received_at)
    WHERE profile_applied = false;

CREATE TABLE scoring_results (
    transaction_id text PRIMARY KEY,
    score integer NOT NULL,
    decision text NOT NULL,
    decision_source text NOT NULL,
    reasons jsonb NOT NULL,
    model_version text NOT NULL,
    rules_version text NOT NULL,
    thresholds jsonb,
    shadow_model_version text,
    shadow_score integer,
    latency_ms double precision NOT NULL,
    scored_at timestamptz NOT NULL
);

CREATE TABLE audit_log (
    id bigserial PRIMARY KEY,
    kind text NOT NULL,
    entity_id text NOT NULL,
    payload jsonb NOT NULL,
    content_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ix_audit_log_entity ON audit_log (kind, entity_id);

CREATE TABLE fraud_labels (
    id bigserial PRIMARY KEY,
    transaction_id text NOT NULL,
    label text NOT NULL,
    reported_by text NOT NULL,
    reported_at timestamptz NOT NULL,
    note text
);
CREATE INDEX ix_fraud_labels_transaction_id ON fraud_labels (transaction_id);

CREATE TABLE runtime_config_versions (
    config_version serial PRIMARY KEY,
    payload jsonb NOT NULL,
    changed_by text NOT NULL,
    reason text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE model_registry (
    model_version text PRIMARY KEY,
    status text NOT NULL,
    feature_set_version text NOT NULL,
    data_source text NOT NULL,
    data_from timestamptz,
    data_to timestamptz,
    metrics jsonb,
    thresholds jsonb,
    artifact_path text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    shadow_since timestamptz,
    approved_by text,
    approved_at timestamptz,
    activated_at timestamptz
);

CREATE TABLE api_callers (
    caller_id text PRIMARY KEY,
    key_hash text NOT NULL UNIQUE,
    rate_limit_per_sec integer NOT NULL,
    active boolean NOT NULL DEFAULT true,
    created_at timestamptz NOT NULL DEFAULT now()
);
"""

# Least privilege for the service role. audit_log: INSERT + SELECT only (append-only).
GRANTS = """
GRANT USAGE ON SCHEMA public TO fraud_app;
GRANT SELECT, INSERT ON audit_log, fraud_labels, transaction_ids, runtime_config_versions
    TO fraud_app;
GRANT SELECT, INSERT, UPDATE ON transactions, scoring_results, model_registry, api_callers
    TO fraud_app;
GRANT USAGE ON SEQUENCE audit_log_id_seq, fraud_labels_id_seq,
    runtime_config_versions_config_version_seq TO fraud_app;
"""

CREATE_ROLE = """
DO $$
DECLARE
    pw text := current_setting('fraud.app_password', true);
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'fraud_app') THEN
        IF pw <> '' THEN
            EXECUTE format('CREATE ROLE fraud_app LOGIN PASSWORD %L', pw);
        ELSE
            CREATE ROLE fraud_app NOLOGIN;
            RAISE NOTICE 'FRAUD_APP_DB_PASSWORD unset: role fraud_app created NOLOGIN';
        END IF;
    ELSIF pw <> '' THEN
        EXECUTE format('ALTER ROLE fraud_app LOGIN PASSWORD %L', pw);
    END IF;
END
$$;
"""


def upgrade() -> None:
    conn = op.get_bind()
    # Unset -> role is created NOLOGIN (no default credential); set -> LOGIN with that password
    # (also applied to an already existing role).
    password = os.environ.get("FRAUD_APP_DB_PASSWORD") or ""
    if not password:
        print("WARNING: FRAUD_APP_DB_PASSWORD unset; fraud_app cannot log in until it is set")
    conn.execute(text("SELECT set_config('fraud.app_password', :p, true)"), {"p": password})
    conn.execute(text(CREATE_ROLE))
    conn.exec_driver_sql(TABLES)  # no parameters -> multi-statement simple query
    now = datetime.now(UTC).date()
    ensure_partitions(conn, now, 3)  # current month + next 3
    conn.execute(
        text(
            "DO $$ BEGIN EXECUTE format('GRANT CONNECT ON DATABASE %I TO fraud_app', "
            "current_database()); END $$"
        )
    )
    conn.exec_driver_sql(GRANTS)


def downgrade() -> None:
    for t in (
        "api_callers",
        "model_registry",
        "runtime_config_versions",
        "fraud_labels",
        "audit_log",
        "scoring_results",
        "transactions",
        "transaction_ids",
    ):
        op.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    # The cluster-wide role `fraud_app` is intentionally left in place.
