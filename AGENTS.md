# AGENTS.md

Guidance for AI coding agents working in this repository. Read this first, then the documents it points to.

## Project

A real-time API that scores one bank payment at a time for fraud risk. It returns a 0–100 `score`, a decision (`allow` | `flag` | `block`) and plain-language `reasons`, within milliseconds. Scoring combines configurable rules, a LightGBM model and a per-sender behaviour profile. It serves **one bank**, handles **real money**, and starts with an **empty transactions table**. Reliability, auditability and security are requirements, not extras.

**Status:** design only. The code is built task by task from `docs/plan.md`.

## Source documents

Read them in this order before starting any task:

| File | What it is | Authority |
|---|---|---|
| `docs/intent.md` | The approved intent and design | The owner's decisions (§8) are final. |
| `docs/spec.md` | What the system must do (MUST/SHOULD/MAY) | Wins over the plan if they conflict. |
| `docs/techstack.md` | The only allowed tools, commands and CI/CD rules | Binding. |
| `docs/plan.md` | 21 test-first tasks, with interfaces and tests | The order of work. |
| `docs/review.md` | Review of the spec and plan (blockers, high, medium, low) | Not yet applied to the plan. |

- If the plan contradicts the spec, follow the spec and say so in your summary.
- Before starting a task, check `docs/review.md` §10 for findings against that task. Apply a fix only when it doesn't depend on an owner decision (review §9). Otherwise implement the plan as written and point out the open finding.
- Never invent values the bank owns: rule limits, flag and block rate targets, home currency, retention, peak TPS (spec §14). Use the plan's placeholders and mark them as placeholders.

## How to work

- Follow `docs/plan.md` one task at a time, in order. Its header names the execution skill to use.
- Each task is test-first: write the failing tests, run them and see them fail, implement, see them pass, then commit with the message the plan gives (`feat: …`, `chore: …`).
- Keep to each task's **Interfaces** block (names, signatures, fields). Later tasks depend on them.
- Don't start the next task with a failing test, a ruff or mypy error, or an out-of-date `uv.lock`.

## Commands

Everything goes through **uv**. Never use `pip`, Poetry, conda or `requirements.txt`.

| Task | Command |
|---|---|
| Install everything, including dev tools | `uv sync` |
| Install exactly as locked (CI) | `uv sync --locked` |
| Add a runtime or dev dependency | `uv add <pkg>` / `uv add --dev <pkg>` |
| Remove a dependency | `uv remove <pkg>` |
| Lint and format | `uv run ruff check . && uv run ruff format .` |
| Type-check | `uv run mypy src` |
| Unit and integration tests | `uv run pytest -m "not acceptance"` |
| One test file | `uv run pytest tests/unit/test_features.py -v` |
| Acceptance suite (needs the Compose stack) | `uv run pytest tests/acceptance -m acceptance` |
| DB migrations | `uv run alembic upgrade head` |
| Run the API locally | `uv run uvicorn fraud.api.app:asgi --reload` |
| Admin CLI | `uv run fraud --help` |

- Integration tests need Docker running: testcontainers starts real PostgreSQL 16 and Redis 7.
- Python is pinned to 3.12 (`.python-version`). uv is pinned to **0.13.17**; match it locally with `uv self update 0.13.17`.

## Hard rules

### Tooling
- Add and remove dependencies only with `uv add` / `uv remove`. Never edit dependencies in `pyproject.toml` by hand; editing tool config there is fine.
- Commit `uv.lock` in the same change as `pyproject.toml`.
- Don't add a library, service or GitHub Action that isn't listed in `docs/techstack.md` without updating that file first.
- LightGBM major upgrades mean retraining and re-registering the model. Don't bump them casually.

### Scoring behaviour
- Scoring uses only the transaction and the **sender's** history. The receiver may appear only as sender behaviour (`new_receiver`, `distinct_receivers_24h`), never through the receiver's own history.
- There is **one** `SenderProfile` and **one** `compute_features`. Live scoring, the DB fallback, profile rebuilds and training all go through them. Never compute a feature a second way for training or for serving.
- Training features use only data from **before** each transaction. No look-ahead.
- Rules can escalate a decision but never downgrade it. `score` always reflects the model, even when a rule decides.
- Every feature has a reason template. Raw feature names never reach the caller.
- Senders in warm-up never get history-based features or reasons.
- Evaluate models with PR-AUC and recall at a fixed false-positive rate, overall and per payment type. **Never use accuracy.**

### Data, audit and security
- Money is `Decimal`, and travels as decimal strings in major units. Timestamps are timezone-aware and stored in UTC. Never use `float` for stored money.
- Logs carry IDs only: never amounts tied to account IDs, and never request bodies.
- Every scoring decision and every config, rule or model change writes an `audit_log` row. The app's DB role has INSERT and SELECT only on `audit_log`. Never add UPDATE or DELETE paths.
- Model governance: a model goes live only through register → shadow → approve → activate, recorded in the audit log. Never activate a model, or change thresholds, by editing the database directly.
- Never commit secrets, `.env` files, API keys or data. `data/raw/` holds the Kaggle Sparkov data, which is downloaded by hand. Add it to `.gitignore` in Task 1 and keep it out of git.
- Treat account IDs as sensitive. Don't put real ones in tests or fixtures.

### Tests
- No mocks for PostgreSQL or Redis in integration tests. Use the testcontainers fixtures in `tests/conftest.py`.
- `tests/unit/` holds pure-Python tests with no I/O. `tests/integration/` needs Docker. `tests/acceptance/` runs against the Compose stack through HTTP and the CLI only.
- Acceptance tests are named `test_acNN_…`, one per spec §13 criterion. They must not need the Kaggle download; use the data in `tests/fixtures/`.

## Layout

The target layout is defined in `docs/plan.md`, "File Structure":

```
src/fraud/
  domain.py, config.py            core types, Settings (FRAUD_* env vars)
  profiles/                       SenderProfile, events, replay, Redis store, rebuild and reconcile
  features/definitions.py         feature specs, templates, compute_features (shared by training and serving)
  rules/engine.py                 structured rules ({feature, op, value}), dry-run mode
  decision.py, reasons.py         decide(); build_reasons()
  db/, audit.py                   SQLAlchemy Core tables and repo; audit records
  runtime_config.py               versioned thresholds, rules and model versions, refreshed without restart
  training/, model/               dataset adapter, training frames, train/evaluate, registry, scorer
  pipeline.py                     ScoringService (spec §4, in order)
  api/                            FastAPI app, schemas, errors, auth, routes
  cli.py                          Typer `fraud` admin CLI
config/rules.default.yaml         starting rules (dry_run)
migrations/                       Alembic
deploy/                           Dockerfile, docker-compose.yml, alerts.yml, RUNBOOK.md
tests/unit, tests/integration, tests/acceptance
```

- Use SQLAlchemy **Core** only (no ORM).
- Admin actions are CLI commands, not HTTP endpoints.

## CI/CD

- The workflow is `.github/workflows/ci-cd.yml`. `docs/techstack.md` §7 describes it.
- On pull requests it runs lint, format, type-check and tests, plus an image build and smoke test.
- On `main` and `v*.*.*` tags it also pushes a candidate image to GHCR, runs the acceptance suite against it, and tags that same digest for release.
- Keep CI green. Run the `check` steps locally before saying a task is done.
- Actions are pinned to full commit SHAs, with a version comment. Keep them pinned.
- `UV_VERSION` in the workflow and the `ghcr.io/astral-sh/uv` tag in `deploy/Dockerfile` must match. Change both together.
- When you write Task 21:
  - The Compose file lives at `deploy/docker-compose.yml`.
  - Its API service has both `build:` and `image: ${FRAUD_IMAGE:-fraud-api:local}`.
  - The image keeps its venv at `/app/.venv` and runs as a non-root user.

## Git

- Work on a branch off `main`, one commit per plan task, using the plan's commit messages.
- Don't push, open pull requests, merge or tag releases unless the user asks.
- Don't rewrite published history.

## When to stop and ask

- A task needs a decision listed in `docs/review.md` §9 or `docs/spec.md` §14.
- The spec and plan disagree in a way that changes behaviour, data or an API contract.
- A fix would weaken an audit, governance or security rule above.
- A test can only pass by changing what it asserts. Ask rather than editing the test.
