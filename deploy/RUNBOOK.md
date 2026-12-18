# Fraud Detection API — Runbook

Operations guide for the real-time payment scoring service (spec: `docs/spec.md`; stack:
`docs/techstack.md`). It handles **real money** for **one bank**. Every scoring decision and every
config, rule and model change is written to the append-only `audit_log`.

Commands below use the Compose stack in this directory. In production run the **same image** and
the **same `fraud` commands** from the bank's platform (Kubernetes Jobs/CronJobs or equivalent),
with credentials injected from the vault.

```bash
export COMPOSE_FILE=deploy/docker-compose.yml   # from the repository root
fraud() { docker compose run --rm cli "$@"; }    # the admin CLI (owner role, shared model volume)
```

---

## 1. Components and roles

| Component | What it is | Credentials |
|---|---|---|
| `api` | FastAPI app, **one uvicorn worker per container** (`uvicorn fraud.api.app:asgi --workers 1`). Scale by adding containers/pods. | `fraud_app` DB role (least privilege) |
| `reconcile` | Sidecar running `fraud profiles reconcile` every minute | `fraud_app` |
| `migrate` | One-shot `alembic upgrade head` | database **owner** |
| `cli` | The `fraud` admin CLI (`--profile admin`, started on demand) | database **owner** |
| `postgres` | PostgreSQL 16: ledger, results, audit log, labels, config, model registry | — |
| `redis` | Redis 7: sender profiles and rate-limit counters (`noeviction`, AOF) | — |
| `prometheus` | Optional (`--profile monitoring`): scrapes `/metrics`, loads `alerts.yml` | metrics token |

**One worker per container.** The Prometheus registry is per process, so several uvicorn workers in
one container would each expose partial counters. Run more containers instead.

**Database roles.**
- `fraud_app` (created by migration 0001 with `FRAUD_APP_DB_PASSWORD`; `NOLOGIN` if unset; narrowed
  by migration 0004) — the API and the reconcile job:
  - `INSERT`+`SELECT` on `audit_log`, `fraud_labels`, `transaction_ids`, `scoring_results` and
    `transactions`; `UPDATE` only on the `transactions` columns `profile_applied`,
    `spend_removed`, `outcome` and `outcome_at`;
  - `SELECT` only on `runtime_config_versions`, `model_registry` and `api_callers`.
  It can never update or delete audit rows, rewrite a stored decision, or change rules,
  thresholds, models or callers, even if the API is compromised.
- The admin CLI uses `FRAUD_DATABASE_URL` = the **owner** role: partitions and imports need DDL,
  and every rules, threshold, model-lifecycle and caller change (`fraud rules load`,
  `fraud config set-thresholds`, `fraud config set-model-can-block`, the model lifecycle
  commands, `fraud callers add`, `fraud callers disable`) is published through it.
  **Recommendation:** give operators a dedicated `fraud_admin` role instead of the owner (not a
  superuser): the privileges the CLI needs on the other tables, but on `audit_log` only
  `INSERT`+`SELECT` (never `UPDATE`, `DELETE` or `TRUNCATE`), so operators cannot rewrite the audit
  trail either. Keep migrations, partitions and imports on the owner role.
- Do **not** run the CLI engine at `REPEATABLE READ`/`SERIALIZABLE`: lifecycle steps rely on
  `READ COMMITTED` plus advisory locks (the default; don't override `isolation_level`).

**Model volume.** The API and the CLI must mount the **same** model directory at the same path
(`FRAUD_MODEL_DIR`, `/models` in the image). `fraud train` writes `/models/<version>/`; the API loads
it from there (read-only mount). A different path on either side means "model cannot be loaded".

---

## 2. Start, stop, upgrade

```bash
docker compose up -d --build        # postgres, redis, migrate (one-shot), api, reconcile
docker compose ps                   # api "healthy" = live; readiness is separate (below)
curl -s localhost:8000/health/ready # 200 only with database + an active model
docker compose logs -f api
docker compose stop                 # keeps data
docker compose down                 # removes containers, keeps volumes
docker compose down -v              # ALSO deletes the database, Redis and models (test stacks only)
```

- `/health/live`: process up (container healthcheck, restart decisions).
- `/health/ready`: database reachable **and** an active model loaded (ruling R8). Redis is reported
  (`degraded`) but never fails readiness: scoring falls back to Postgres. Use it for the load
  balancer only.
- Upgrades: pull the new image **by digest** (CI publishes the digest the acceptance suite tested),
  run `migrate`, then roll the API containers. Migrations are forward-only in practice.
- **Migration 0003** builds two `scoring_results` indexes **non-concurrently** inside the migration
  transaction: on a large table it holds a write lock while building. Run it in a quiet period.
- **Migration 0004** narrows the `fraud_app` grants (§1) and builds the partial index
  `ix_transactions_unremoved_spend` (the reconcile spend-removal sweep) **non-concurrently** on
  every `transactions` partition: it holds a write lock on `transactions` while it builds, so run
  it in a quiet period. After it, the API can no longer publish config: use the admin CLI.

---

## 3. First-time setup (go-live)

Run in order. Every mutating command needs `--by NAME --reason TEXT` (recorded in the audit log).

1. **Secrets.** Put the owner password, `FRAUD_APP_DB_PASSWORD` and `FRAUD_METRICS_TOKEN` in the
   vault (Compose: `deploy/.env`, copied from `.env.example`; never the dev defaults).
2. **Migrate:** `docker compose up -d migrate` (or `docker compose up -d`, which runs it first).
3. **Partitions:** `fraud db ensure-partitions --months-ahead 3` (migration 0001 already creates
   this month + 3; importing older history creates its own months).
4. **Mark the profile store ready:** `fraud profiles rebuild` (on an empty ledger this only sets the
   `profiles:ready` marker; until then every request uses the Postgres fallback).
5. **Optional backfill** of historical payments (FR-19): see §7.
6. **Rules — the go-live gate (review H11).** `config/rules.default.yaml` ships every rule in
   `dry_run` with **placeholder** values. The bank signs off values and modes, then:
   ```bash
   fraud rules load /path/to/rules.bank.yaml --by risk.owner --reason "go-live rules, ticket #…"
   fraud rules list            # check mode=active for the rules meant to block/flag
   ```
   The API logs `no active block rule configured` at startup while no active block rule exists:
   with `model_can_block=false` nothing can be blocked at all.
7. **Callers:** one per calling system; the key is printed **once** (only a hash is stored):
   ```bash
   fraud callers add payment-switch --rate 200 --by ops.name --reason "go-live"   # rate = req/s
   fraud callers list
   fraud callers disable payment-switch --by ops.name --reason "key rotation"
   ```
   A disabled caller keeps working for up to 30 s (auth cache), up to 300 s if the API cannot reach
   the database. Rotate a key = add a new caller name, switch the caller over, disable the old one.
8. **Provisional model** (spec §9, review B1/B2):
   ```bash
   docker compose run --rm -v /secure/data:/data:ro cli \
     train --source sparkov --data /data/fraudTrain.csv --data /data/fraudTest.csv
   fraud models show fraud-gbt-YYYY.MM.N      # PR-AUC, recall@FPR, per payment type, thresholds
   fraud models shadow   fraud-gbt-YYYY.MM.N --by ops.name   --reason "provisional model"
   fraud models approve  fraud-gbt-YYYY.MM.N --by risk.owner --reason "sign-off ref …"
   fraud models activate fraud-gbt-YYYY.MM.N --initial --by ops.name --reason "go-live"
   ```
   - `--initial` (ruling R2) is allowed **only if no model has ever been active**. It still needs the
     approval and skips the 14-day shadow period; the audit row records the skip.
   - **The provisional Sparkov model is not fit to make money decisions** (review B1): it is
     trained on public US-dollar card data. It runs with a `feature_mask` that drops the
     absolute-amount and account-age features (`amount`, `sum_10m`, `sum_1h`, `sum_24h`,
     `account_age_days`), it has only seen `card` payments, and its thresholds come from Sparkov
     validation data. Keep `model_can_block=false`, let the bank's active rules do the blocking,
     and replace it with a bank-data model (§6) as soon as enough labels exist.
   - The Kaggle Sparkov data is a manual download into `data/raw/` (git-ignored); check its licence.
9. **Thresholds** (placeholders until the bank confirms its ≤1 % flag / ≤0.1 % block targets):
   activation installs the model's recommended thresholds; change them with
   `fraud config set-thresholds --flag N --block M --by … --reason …`. Changes reach every API
   container within `FRAUD_CONFIG_REFRESH_SECONDS` (5 s), with no restart.
10. Check `curl -s localhost:8000/health/ready` → 200, then point callers at the service.

## 4. Turning on model blocking

`model_can_block` starts `false` (FR-17): the model alone can at most `flag`. Only after the bank
has reviewed live flag precision on its own data:

```bash
fraud config set-model-can-block true --by risk.owner --reason "approved by … on …"
fraud config show
```
Turn it off the same way (`false`). Both are audited (`config_change`).

## 5. Model lifecycle (spec §10)

register → **shadow** → **approve** → **activate**, each audited; never edit the database by hand.

```bash
fraud models list
fraud models shadow V  --by … --reason …     # scored alongside the active model, logged only
fraud models compare V --days 14             # disagreement, PR-AUC/recall on labelled payments
fraud models approve V --by risk.owner --reason …  # the risk owner, not the preparer
fraud models activate V --by … --reason …    # refused until shadow_period_days (14) have passed
fraud models retire V --by … --reason …      # candidate/shadow only
```
- `activate` installs the model's recommended thresholds unless `--keep-thresholds`.
- **Rollback** (emergency, no shadow checks, audited): `fraud models rollback --by … --reason …`
  restores the previous model **and** the thresholds and `model_can_block` in force before it.
  Effective within 5 s on every container.
- The audit trail: `fraud audit list --kind model_activated --kind model_rolled_back`.
- Approval identity is the free-text `--by` (review H12: not verified, no four-eyes rule). Enforce
  "approver ≠ preparer" procedurally until that is built.
- A LightGBM **major** upgrade requires retraining and re-registering (artefacts are tied to it).

## 6. Scheduled jobs

| Job | Schedule | Command | Role |
|---|---|---|---|
| Profile reconcile | every minute | `fraud profiles reconcile` (exit 1 if any item failed) | `fraud_app` |
| Partitions | monthly (before month end) | `fraud db ensure-partitions --months-ahead 3` | owner |
| Retrain | monthly | `fraud retrain --until YYYY-MM-01` → registers a **candidate** only | owner |

- `retrain` trains on the bank's own labels (`--source bank`). Rows without a mature label
  (`FRAUD_LABEL_MATURITY_DAYS`, 30 — a placeholder per payment type, review Low) are dropped;
  unlabelled blocked or declined/abandoned payments are **excluded**, not counted as legitimate
  (ruling R7). Promotion is always shadow → approve → activate.
- Missing partitions: rows land in `transactions_default`; alert on it and run ensure-partitions.

## 7. History import (FR-19)

```bash
docker compose run --rm -v /secure/history:/data:ro cli \
  import-history /data/history.csv --caller core-banking-backfill
```
- CSV header: `transaction_id, sender_account_id, receiver_account_id, amount, currency,
  timestamp, payment_type` and optional `channel, sender_account_opened_at, outcome, label,
  label_reported_at` (same validation as the API; home currency only).
- Needs the **owner** role (creates monthly partitions). Rows are stored **unscored**; labels are
  written; at the end **all** profiles are rebuilt — run it in a quiet period.
- Exit 0 ok; 1 some rows rejected (reported by row number and field name, never values); 2 the run
  failed. After exit 2 run `fraud profiles rebuild` (**not** reconcile). Re-running a file is safe.

## 8. Profiles: rebuild vs reconcile

| Situation | Run |
|---|---|
| A profile update failed after a committed decision (Redis blip) | nothing — the reconcile job applies it (≥ 60 s later) |
| Backlog alert (`FraudUnappliedBacklogHigh`) | check the reconcile job, then `fraud profiles reconcile` by hand |
| Redis lost its data / was replaced / restored from an old snapshot | `fraud profiles rebuild` |
| After a failed `import-history` | `fraud profiles rebuild` |
| Profile schema or feature-window change | `fraud profiles rebuild` |
| Inspect one sender | `fraud profiles show SENDER` (sensitive output) |

- `reconcile` applies only **scored** transactions whose profile update is missing, and skips a
  row that was applied since it was listed (e.g. by a rebuild). Imported history rows are made
  consistent by `rebuild` only (the import runs one at its end).
- `rebuild` clears `profiles:ready`, deletes `profile:v1:*`, replays the **full** ledger history
  (ruling R3), writes profiles back and sets the marker again. While it runs, requests use the
  Postgres fallback. It is **not generation-based** (review H10): a live update between the
  rebuild's read and write can be overwritten — run it in a quiet period, then let reconcile run.
- Redis must run with `maxmemory-policy noeviction` (profiles have no TTL; an evicted profile would
  silently reset a sender's history) and with persistence (AOF) so `profiles:ready` survives
  restarts. Size memory for the number of senders.

## 9. Outages

**Redis down or hung** (review H9). Per request the API waits at most ~50 ms on Redis
(`FRAUD_REDIS_TIMEOUT_SECONDS`, no hot-path retry), then:
- profiles come from Postgres (full sender replay, `FRAUD_PROFILE_DB_FALLBACK_TIMEOUT_MS` = 30 ms
  statement timeout); if that also fails → **503** `scoring_unavailable` (callers apply their own
  fail-open/fail-closed policy);
- profile updates fail and are left for reconcile (`fraud_profile_update_failures_total`);
- the **rate limiter fails open** for `FRAUD_RATELIMIT_BREAKER_SECONDS` (5 s) at a time
  (`fraud_fail_open_total{component="rate_limiter"}`): callers are not rate limited meanwhile;
- readiness stays 200 (`redis: degraded`).
When Redis returns **with** its data, reconcile catches up. If it returns **empty**, run
`fraud profiles rebuild` (until then every request uses the fallback: watch p95).

**Postgres down.** Scoring returns 503 at once (connection refused); readiness fails; known
callers keep authenticating from the cache for up to 300 s.

**Postgres hung** (accepts connections but never answers, e.g. a storage stall or a network
black hole). Every scoring call has a deadline, `FRAUD_SCORE_DEADLINE_MS` (500 ms): past it the
caller gets **503** `scoring_unavailable` with `Retry-After` and
`fraud_fail_closed_total{reason="deadline"}` is incremented. The worker thread is abandoned, not
killed: it ends when the database answers or the connection's own timeouts drop it, and because
the deadline has passed it **stores nothing** (no decision, no profile update). Other bounds:
- caller authentication: one request refreshes the caller cache and waits at most
  `FRAUD_AUTH_REFRESH_TIMEOUT_MS` (200 ms); all others use the cached callers meanwhile (up to
  `FRAUD_AUTH_STALE_MAX_SECONDS`); runtime config likewise keeps serving the cached version;
- `/health/ready` answers within ~1 s (`not_ready`, unfinished checks reported as `timeout`);
- API connections: `connect_timeout` 2 s, TCP keepalives (5 s idle, 2 s interval, 3 probes),
  `tcp_user_timeout` 3 s, and per-session `statement_timeout` 1 s
  (`FRAUD_DB_STATEMENT_TIMEOUT_MS`), `lock_timeout` 1 s and
  `idle_in_transaction_session_timeout` 10 s. The admin CLI and the reconcile job do not use these
  (long-running jobs keep the server defaults).
Feedback, outcome and `GET /v1/transactions/{id}` have **no** deadline: during a stall they wait
(bounded only by the connection timeouts above, which a stalled-but-acknowledging peer does not
trigger). While the database is stalled, abandoned threads can hold up to `pool_size + max_overflow` (20)
connections (`fraud_db_pool_in_use` at 20); they are released when the stall ends. Fail over the
database; no API restart is needed afterwards.

**Retry after a 503 (FR-4).** A call that passed its last check just before the deadline may
still have stored its decision although the caller got 503. A retry with the same
`transaction_id` and payload then returns that **stored** result (idempotency), never a second
decision. Callers must therefore retry with the same `transaction_id`, not a new one.

## 10. Backup and restore

- **Postgres is the system of record** (ledger, scoring results, audit log, labels, config, model
  registry). Use the platform's PITR backups (WAL archiving) on the HA cluster; test restores.
  `audit_log` must be kept for the bank's retention period — back it up like the ledger.
- **Model artefacts** (`/models`) must be backed up with the database: the registry points at them
  and `fraud audit replay` re-scores with them. Store them on durable, versioned storage.
- **Redis** is a cache: never restore it from backup. After a restore of Postgres (or of Redis),
  run `fraud profiles rebuild`.
- Restore drill: restore Postgres to a point in time → mount the matching `/models` → start the API
  → `fraud profiles rebuild` → `fraud models list` / `config show` → `/health/ready`.

## 11. Data retention (NFR-7) — PLACEHOLDER

The bank's retention policy is not yet supplied (spec §14). Until it is: keep everything. Monthly
`transactions` partitions can later be detached/archived per policy; `audit_log` and
`scoring_results` are not partitioned yet (review M9). Retention changes are an owner decision.

## 12. Monitoring and alerts

- `GET /metrics` (Prometheus text format). If `FRAUD_METRICS_TOKEN` is set it requires
  `Authorization: Bearer <token>`; **if unset it is open**. It shares the API port, so the ingress
  must not route `/metrics` and the network policy must allow only the monitoring network.
- Alert rules: `deploy/alerts.yml` (validated by `tests/unit/test_alerts_file.py`, `promtool check
  rules`). Every numeric threshold marked **PLACEHOLDER** is for the bank to confirm. Main alerts:
  API down / not ready, scoring 503s, 5xx rate, p95 > 50 ms and p99 > 100 ms (NFR-1), DB pool
  saturation, unapplied-profile backlog, profile update failures, DB-fallback share, rate limiter
  failing open, failed-auth spikes, active/shadow model load failures, shadow disagreement, flag and
  block rate above target, decision-mix drift (1 h vs 7 d), score drift.
- Admin CLI runs are separate processes: their counters are not scraped. Profile drift is watched
  through the API's `fraud_unapplied_backlog` gauge.
- Local: `docker compose --profile monitoring up -d prometheus` → http://127.0.0.1:9090.

## 13. Logs and sensitive data

- Logs are JSON on stdout, one line per event, with `request_id`. They carry **IDs only**: no
  amounts, no request bodies, no keys; exception **messages** are never logged (type + frames only).
  The admin CLI (including the scheduled `fraud profiles reconcile`) writes the same JSON logs to
  **stderr** (its stdout is command output) and its database errors never echo bound values.
- The per-request `scored` line carries `transaction_id`, `sender_account_id`, `decision` and
  `score`. **Together these are sensitive** (they say which account's payment was blocked): restrict
  log access to the operations team, keep log retention within the bank's policy, and never ship
  logs to systems outside the bank's controls.
- CLI output of `fraud audit show|replay` and `fraud profiles show` contains account ids, amounts and
  receivers: treat it as confidential data.

## 14. Deployment requirements outside this repository

- **High availability:** PostgreSQL with synchronous replica and automatic failover; Redis with
  Sentinel or a managed HA service (spec NFR-2); at least two API containers behind the load balancer.
- **Encryption at rest** for Postgres, Redis persistence, backups and the model volume.
- **TLS everywhere:** mTLS/TLS at the ingress (per the bank's standard; spec §5.1); TLS to Postgres
  (`?sslmode=verify-full` in `FRAUD_DATABASE_URL`) and Redis (`rediss://`) — not configured in the
  Compose stack.
- **Secrets** from the bank's vault (DB passwords, metrics token); caller keys are shown once.
- **Ingress/WAF:** throttle failed authentication (the app does not rate-limit failed auth), block
  `/metrics` and `/docs`, cap request size.
- **Retention policy**, and **replica count sized from the bank's real peak TPS** (spec §14, still
  unknown). One API container = one uvicorn worker (§1); on a laptop it met NFR-1 at ≤ 4 concurrent
  requests and carried about 110–136 scoring requests/s, and did **not** meet it at 10+ concurrent
  requests. Measure on the bank's hardware with `scripts/loadtest.py`, then set the replica count so
  each worker stays within the concurrency at which NFR-1 holds.

## 15. Local development notes

- macOS: LightGBM needs OpenMP: `brew install libomp`. The Linux image installs `libgomp1`.
- `uv` only (`uv sync`, `uv run …`); uv 0.13.17 is pinned in the Dockerfile and CI.
- Acceptance suite: `uv run pytest tests/acceptance -m acceptance` (starts this stack; see
  `tests/acceptance/_stack.py` for options). Load test: `scripts/loadtest.py --help`.
- Acceptance #1's load level — 1000 requests at concurrency 4 against one worker — is a
  **PLACEHOLDER** until the bank supplies its peak TPS (spec §14). It is a load one worker is known
  to carry within NFR-1, not the expected production load. Override it with
  `FRAUD_ACCEPTANCE_LOAD_REQUESTS` and `FRAUD_ACCEPTANCE_LOAD_CONCURRENCY` (per-worker concurrency).

## 16. Open owner decisions (spec §14, review §9) — the values in use are PLACEHOLDERS

| Item | Placeholder in use |
|---|---|
| Peak TPS and number of accounts (sizing) | unknown; see §14 |
| Flag/block rate targets | ≤ 1 % / ≤ 0.1 % (threshold choice, alerts) |
| Availability target | 99.95 % (spec NFR-2, to confirm) |
| Data retention policy | none yet (§11) |
| Authentication standard | per-caller API keys; mTLS at the ingress if required |
| Home currency | `FRAUD_HOME_CURRENCY=NGN` |
| Foreign-currency policy (M16) | rejected with 400 |
| Bank time zone (M15) | `FRAUD_BANK_TIMEZONE=UTC` |
| Rule values and which rules are active at go-live (H11) | all `dry_run`, placeholder values |
| First model without the 14-day shadow (B2) | `activate --initial`, audited |
| Label/outcome permissions, four-eyes approval (H12) | not enforced |
| Late payments > 24 h | rejected (`FRAUD_MAX_PAST_AGE_HOURS=24`) |
| Label maturity per payment type | 30 days for all |
| Parallel bursts (M7) | gap accepted for now |
| Flagged-but-unreviewed payments count as spend | yes |
| Shadow period | 14 days (`FRAUD_SHADOW_PERIOD_DAYS`) |
| Alert thresholds | marked PLACEHOLDER in `alerts.yml` |

## 17. Known gaps (not implemented; ruling R4 and later rulings)

| Id | Gap | Mitigation |
|---|---|---|
| B1 | Provisional model trained on Sparkov (USD, card only); no FX conversion | `feature_mask` drops absolute-amount and account-age features; rules block; retrain on bank data |
| M16 | Foreign-currency payments are rejected, not scored | owner decision; callers must not send them |
| H6 | Training replays by timestamp, live scores by arrival: **late or concurrent arrivals** break training/serving parity; bank models are not trained from audited feature vectors | in-order parity is tested (acceptance 7); 24 h arrival window |
| H6-labels | Fraud labels are timed at `reported_at` (never before the payment): a label posted late but back-dated before the sender's later payments puts the confirmed-fraud mark into those payments' **training** features, which live scoring could not have known (look-ahead). `fraud audit replay` of such a payment shows a `training_features` mismatch | report labels with the time they were actually confirmed, not the fraud's occurrence time; review `training_features` mismatches before retraining |
| H7 | Audit rows have a per-row hash only: no hash chain, no external anchor (`fraud audit replay` detects corruption, not a rewrite with a recomputed hash) | DB access control; WORM/backup of audit_log |
| H10 | Profile rebuild is not generation-based (races with live updates) | rebuild in quiet periods, then reconcile |
| H12 | No caller scopes (any caller can label/read any transaction); `--by` is self-declared; no four-eyes approval | separate callers per system; procedural approval control |
| M7 | Parallel bursts from one sender see the same pre-burst profile (no atomic burst counters) | owner decision |
| M8 | A later `legitimate` label does not clear `confirmed_fraud`; `declined` → `completed` does not re-add spend | a rebuild does **not** clear the mark: it replays every stored label, and labels are never deleted (FR-7), so it reproduces it. Rules never downgrade a decision, so there is no override: the `RECENT_CONFIRMED_FRAUD` rule (when active) keeps escalating for its window (90 days, placeholder) and the model keeps the `prior_confirmed_fraud` feature. Review such senders' flags/blocks by hand. The missing spend after `declined` → `completed` keeps the sender's spend features slightly low until that payment leaves the windows |
| M14 | Training and rebuild replay in one process (no parallel replay) | fine at current scale; revisit at bank scale |
| H3 | `fraud thresholds recommend --from-live` not built | set thresholds from live flag/block rates by hand |
| — | Fixed-window rate limiter admits up to 2× the rate across a window boundary | size `--rate` accordingly |
| — | Failed authentication is not rate limited in the app | ingress/WAF throttling |
| — | Uvicorn runs one worker per container (per-process metrics) | scale horizontally |

The acceptance suite keeps these visible: `tests/acceptance/test_known_gaps.py` (strict xfail or
skip, each with its gap id).
