# Fraud Detection API

A real-time API that scores **one bank payment at a time** for fraud risk. For each payment it
returns a 0–100 `score`, a `decision` (`allow` | `flag` | `block`), plain-language `reasons` and the
`model_version`, within milliseconds. Scoring combines configurable rules, a LightGBM model and a
per-sender behaviour profile, using **only the payment and the sender's own history**. It serves
one bank, handles real money and starts with an empty ledger; every decision and every rule,
threshold and model change is audited.

- Specification: `docs/spec.md` · Stack: `docs/techstack.md` · Operations: [deploy/RUNBOOK.md](deploy/RUNBOOK.md)
- Status: all 21 plan tasks implemented. The provisional model is **not fit for money decisions**
  until it is retrained on the bank's own labelled data (see [Known gaps](#known-gaps)).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) (0.13.17 is pinned in CI and the image), Docker with
Compose v2, and on macOS `brew install libomp` (LightGBM's OpenMP runtime).

```bash
uv sync                                   # Python 3.12 + all dependencies (dev included)
uv run ruff check . && uv run ruff format --check . && uv run mypy src
uv run pytest -m "not acceptance"         # unit + integration (integration needs Docker)

# The stack: postgres, redis, migrate (one-shot), api, reconcile
docker compose -f deploy/docker-compose.yml up -d --build
export COMPOSE_FILE=deploy/docker-compose.yml
fraud() { docker compose run --rm -v "$PWD/tests/fixtures:/fixtures:ro" cli "$@"; }

# First model, caller and rules (synthetic fixture data; see RUNBOOK §3 for a real go-live)
fraud profiles rebuild
fraud rules load config/rules.default.yaml --by you --reason "starting rules (dry_run)"
fraud train --source sparkov --data /fixtures/sparkov_synthetic.csv   # prints "registered V"
fraud models shadow   V --by you   --reason "first model"
fraud models approve  V --by owner --reason "first model"
fraud models activate V --initial --by you --reason "first model"
fraud callers add my-system --rate 100 --by you --reason "local test"   # prints the API key once
curl -s localhost:8000/health/ready

curl -s localhost:8000/v1/transactions/score -H "Authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{
    "transaction_id": "txn-1", "sender_account_id": "acc-a", "receiver_account_id": "acc-b",
    "amount": "250000.00", "currency": "NGN", "timestamp": "'"$(date -u +%FT%TZ)"'",
    "payment_type": "transfer", "channel": "mobile"}'

uv run pytest tests/acceptance -m acceptance -v   # acceptance suite (starts the stack itself)
docker compose down -v                            # throw the local stack away
```

`config/rules.default.yaml` loads every rule in `dry_run` (logged, never decisive) with
**placeholder** values. Nothing can be blocked until the bank activates rules with its own values or
turns on model blocking (RUNBOOK §3 "go-live gate", §4).

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/transactions/score` | Score a payment (idempotent on `transaction_id`; 409 on a reused id with a different payload) |
| POST | `/v1/transactions/{id}/feedback` | Fraud label `fraud` / `legitimate` (202) |
| POST | `/v1/transactions/{id}/outcome` | Outcome `completed` / `declined` / `abandoned` (202) |
| GET | `/v1/transactions/{id}` | Stored payment, result, latest label and outcome |
| GET | `/health/live`, `/health/ready` | Liveness; readiness = database + active model |
| GET | `/metrics` | Prometheus metrics (bearer `FRAUD_METRICS_TOKEN`; keep internal) |

Auth: `Authorization: Bearer <caller key>` (keys from `fraud callers add`). Errors:
`{"request_id", "error": {"code", "message", "details"}}`. Amounts are decimal strings in major
units; timestamps are ISO 8601 with a time zone. OpenAPI at `/docs` (block it at the ingress).

## Architecture

A **modular monolith**: one deployable `fraud` package; modules talk through the interfaces in
`docs/plan.md`. The same code runs the API, the admin CLI and the training jobs.

```
src/fraud/
  domain.py, config.py      core types (Transaction, ScoreResult, Decision); Settings (FRAUD_*)
  validation.py             request-shape checks shared by the API and the importer
  profiles/                 SenderProfile (pure), events, replay; Redis store + DB fallback;
                            rebuild and reconcile (maintenance.py)
  features/definitions.py   the ONE compute_features + feature specs, reason codes and templates
  rules/engine.py           structured rules {feature, op, value}, active / dry_run
  decision.py, reasons.py   decide() (rules escalate, never downgrade); build_reasons()
  db/                       SQLAlchemy Core tables, repository, monthly partitions
  audit.py, audit_replay.py audit payloads + content hash; decision reconstruction (read-only)
  runtime_config.py         versioned thresholds / rules / model versions, refreshed without restart
  training/                 Sparkov adapter, point-in-time training frames, train/evaluate
  model/                    registry + governed lifecycle (shadow/approve/activate/rollback), scorer
  pipeline.py               ScoringService: spec §4 steps 1–12 in order
  feedback.py, importer.py  labels/outcomes; bulk history import (unscored)
  api/                      FastAPI app (lazy `asgi`), schemas, errors, auth + rate limit, routes
  metrics.py, logging_config.py   Prometheus registry; JSON logs with IDs only
  cli.py                    `fraud` admin CLI (Typer)
config/rules.default.yaml   starting rules (all dry_run, placeholder values)
migrations/                 Alembic (0001 schema + fraud_app role/grants, 0002, 0003, 0004 least-privilege grants)
deploy/                     Dockerfile, docker-compose.yml, alerts.yml, prometheus.yml, RUNBOOK.md
scripts/loadtest.py         load test (NFR-1)
tests/unit, tests/integration (testcontainers), tests/acceptance (Compose stack, HTTP + CLI only)
```

Scoring path (spec §4): validate → idempotency → sender profile (Redis, else Postgres replay within
30 ms, else 503) → features (warm-up masking) → rules → active model (+ shadow, logged only) →
decide → reasons → persist transaction + result + audit atomically → update profile (failures left
for `profiles reconcile`) → respond.

## Commands

| Task | Command |
|---|---|
| Install | `uv sync` (CI: `uv sync --locked`) |
| Lint / format / types | `uv run ruff check . && uv run ruff format . && uv run mypy src` |
| Unit + integration tests | `uv run pytest -m "not acceptance"` |
| Acceptance suite | `uv run pytest tests/acceptance -m acceptance` |
| Migrations | `uv run alembic upgrade head` (owner role) |
| API locally | `uv run uvicorn fraud.api.app:asgi --reload` |
| Admin CLI | `uv run fraud --help` (or `docker compose run --rm cli --help`) |
| Load test | `uv run python scripts/loadtest.py --url=URL --key="$KEY" --requests=5000 --concurrency=50 --metrics-token=T` (use `--key=…`: keys may start with `-`) |
| Image | `docker build -f deploy/Dockerfile .` |
| Stack | `docker compose -f deploy/docker-compose.yml up -d --build` |

CLI groups: `train`, `retrain`, `import-history`, `profiles rebuild|reconcile|show`,
`config show|set-thresholds|set-model-can-block`, `rules load|list`, `callers add|disable|list`,
`models list|show|shadow|approve|activate|rollback|retire|compare`, `db ensure-partitions`,
`audit show|list|replay`. Every mutating command needs `--by` and `--reason` (audited).

## Configuration

Environment variables (`FRAUD_` prefix, read by `fraud.config.Settings`). **PLACEHOLDER** = a value
the bank owns (spec §14) or still has to confirm.

| Variable | Default | Notes |
|---|---|---|
| `FRAUD_DATABASE_URL` | — (required) | API/reconcile: `fraud_app` role; CLI/migrations: owner role |
| `FRAUD_REDIS_URL` | — (required) | |
| `FRAUD_MODEL_DIR` | — (required; `/models` in the image) | shared by API (read) and CLI (write) |
| `FRAUD_HOME_CURRENCY` | — (required; compose: `NGN`) | **PLACEHOLDER** (spec §14) |
| `FRAUD_BANK_TIMEZONE` | `UTC` | **PLACEHOLDER** (review M15) |
| `FRAUD_PAYMENT_TYPES` | `transfer,card,wallet,bill,withdrawal,other` | JSON list; must match the model |
| `FRAUD_WARMUP_MIN_TRANSACTIONS` / `_DAYS` | `10` / `14` | spec §9 |
| `FRAUD_PROFILE_DB_FALLBACK_TIMEOUT_MS` | `30` | spec §4 step 3 |
| `FRAUD_REDIS_TIMEOUT_SECONDS` | `0.05` | hot-path Redis socket timeouts (H9) |
| `FRAUD_MAX_MODEL_REASONS` | `3` | |
| `FRAUD_MAX_REQUEST_BYTES` | `16384` | |
| `FRAUD_DB_POOL_SIZE` / `_MAX_OVERFLOW` / `_POOL_TIMEOUT_SECONDS` | `10` / `10` / `2.0` | also caps concurrent scoring |
| `FRAUD_SCORE_DEADLINE_MS` | `500` | a scoring call not done by then gets 503 `scoring_unavailable` (spec §13 #11) |
| `FRAUD_AUTH_REFRESH_TIMEOUT_MS` | `200` | wait for a caller-table refresh, then use the cached callers |
| `FRAUD_DB_CONNECT_TIMEOUT_SECONDS` / `FRAUD_DB_TCP_USER_TIMEOUT_MS` / `FRAUD_DB_STATEMENT_TIMEOUT_MS` | `2` / `3000` / `1000` | API engine only (plus TCP keepalives, `lock_timeout` 1 s, `idle_in_transaction_session_timeout` 10 s); the CLI keeps server defaults |
| `FRAUD_CONFIG_REFRESH_SECONDS` | `5` | config/model switches reach every container within this |
| `FRAUD_AUTH_CACHE_SECONDS` / `FRAUD_AUTH_STALE_MAX_SECONDS` | `30` / `300` | |
| `FRAUD_RATELIMIT_BREAKER_SECONDS` | `5.0` | limiter fails open this long after a Redis error |
| `FRAUD_MAX_FUTURE_SKEW_SECONDS` / `FRAUD_MAX_PAST_AGE_HOURS` | `300` / `24` | arrival window; **PLACEHOLDER** (late payments) |
| `FRAUD_MAX_CLOCK_SKEW_SECONDS` | `300` | feedback/outcome times |
| `FRAUD_RECONCILE_LABEL_WINDOW_HOURS` | `48` | |
| `FRAUD_IMPORT_BATCH_SIZE` / `FRAUD_IMPORT_MAX_REPORTED_REJECTIONS` | `500` / `1000` | |
| `FRAUD_RECEIVER_MEMORY` | `1000` | known receivers kept per sender |
| `FRAUD_LABEL_MATURITY_DAYS` | `30` | **PLACEHOLDER** (per payment type, review Low) |
| `FRAUD_SHADOW_PERIOD_DAYS` | `14` | **PLACEHOLDER** (spec §10) |
| `FRAUD_METRICS_TOKEN` | unset = `/metrics` open | set it in every deployment |
| `FRAUD_METRICS_BACKLOG_AGE_SECONDS` / `_CACHE_SECONDS` / `_TIMEOUT_MS` | `60` / `15` / `2000` | |
| `FRAUD_LOG_LEVEL` | `INFO` | |
| `FRAUD_APP_DB_PASSWORD` | unset → `fraud_app` is NOLOGIN | read by migration 0001 only |

Runtime configuration (in the database, versioned and audited, changed with the CLI): flag/block
thresholds (default 70/95 until a model is activated; **PLACEHOLDER** targets ≤1 % flag, ≤0.1 %
block), `model_can_block` (default `false`), active/shadow model versions, rules.

## Testing

- `tests/unit`: pure Python. `tests/integration`: real PostgreSQL 16 and Redis 7 via
  testcontainers (no mocks). `tests/acceptance`: one test per spec §13 criterion
  (`test_ac01_…`–`test_ac12_…`) against the Compose stack through HTTP and the `fraud` CLI only, with
  synthetic data from `tests/fixtures/` (no Kaggle download, no real account ids);
  `test_known_gaps.py` keeps every unimplemented finding visible as a strict xfail or skip.
- Fixture data is generated deterministically by `tests/fixtures/make_*_synthetic.py`.

### Load test results (NFR-1: p95 ≤ 50 ms, p99 ≤ 100 ms inside the service)

Measured on a developer laptop (Apple silicon, Docker Desktop, 8 CPUs), **one** API container with
one uvicorn worker, Postgres and Redis in Compose — not production hardware:

| Concurrency | Throughput | Server p50 / p95 / p99 (ms) | NFR-1 |
|---|---|---|---|
| 1 | 75 req/s | 8.4 / 22.3 / 24.5 | met |
| 4 | 129–136 req/s | 20.3 / 45.8 / 49.6 | met |
| 10 | 108 req/s | 69.4 / 140.9 / 205.0 | **not met** |
| 50 | 107 req/s | 172.6 / 250+ / 250+ | **not met** |

**NFR-1 is met at ≤4 concurrent requests per worker and not at 10+ concurrent requests per
worker.** One worker saturates at roughly 110–136 scoring requests/s; beyond that, requests queue
inside the process and the in-service latency grows. Each container runs **one uvicorn worker**
(Prometheus metrics are per process), so capacity comes from **replicas**: the bank must size the
replica count from its real peak TPS (spec §14, still unknown), measured on its own hardware with
`scripts/loadtest.py`, so that no worker sees more concurrency than it can carry within NFR-1.

The acceptance suite's load run (acceptance #1: 1000 requests at concurrency 4, one worker) is a
**PLACEHOLDER** tied to that peak TPS: it checks that a single worker meets NFR-1 at a load it can
carry, not that the deployment meets the bank's peak. Override it with
`FRAUD_ACCEPTANCE_LOAD_REQUESTS` and `FRAUD_ACCEPTANCE_LOAD_CONCURRENCY`.

## Known gaps

Review findings that were deliberately **not** implemented (ruling R4 and later rulings); details
and mitigations in [RUNBOOK §17](deploy/RUNBOOK.md#17-known-gaps-not-implemented-ruling-r4-and-later-rulings):

- **B1** — provisional model trained on Sparkov (USD card data), no FX conversion; handled with a
  `feature_mask` (no absolute-amount or account-age features). Not for real money decisions.
- **M16** — foreign-currency payments are rejected (owner decision).
- **H6** — late/concurrent arrivals break training/serving parity; no training from audited vectors.
- **H6-labels** — a fraud label back-dated (`reported_at`) before later payments of the sender
  leaks into those payments' training features (look-ahead); live scoring could not know it.
- **H7** — no audit hash chain or external anchor (per-row hash only).
- **H10** — profile rebuild is not generation-based (run it in a quiet period).
- **H12** — no caller scopes, self-declared `--by`, no four-eyes approval.
- **M7** — parallel bursts can pass the velocity checks (no atomic burst counters).
- **M8** — a later `legitimate` label does not clear confirmed fraud; `declined → completed` does
  not re-add spend (labels are never deleted; a rebuild reproduces the same mark).
- **M14** — no parallel replay for bank-scale training/rebuilds.
- **H3** — `thresholds recommend --from-live` not built.
- Fixed-window rate limiter (up to 2× at a window boundary); failed authentication is not rate
  limited in the app (ingress/WAF); one worker per container (scale by replicas).
