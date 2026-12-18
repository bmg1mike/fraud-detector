from typing import Any

import pytest
from _fixtures import env, trained  # noqa: F401  (shared fixtures)

DEFAULT_KEY = "test-default-key-not-a-secret"


@pytest.fixture(autouse=True)
def _default_api_key(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Existing API tests send a default key; test_auth.py exercises auth itself."""
    if "env" not in request.fixturenames or request.node.get_closest_marker("raw_auth") is not None:
        return
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from fraud.api.auth import hash_key

    e = request.getfixturevalue("env")
    with e.admin.begin() as c:
        c.execute(text("TRUNCATE api_callers"))
        c.execute(
            text(
                "INSERT INTO api_callers (caller_id, key_hash, rate_limit_per_sec) "
                "VALUES (:i, :h, 100000)"
            ),
            {"i": "test-caller", "h": hash_key(DEFAULT_KEY)},
        )
    orig = TestClient.__init__

    def init(self: Any, *a: Any, **k: Any) -> None:
        k["headers"] = {"Authorization": f"Bearer {DEFAULT_KEY}", **(k.get("headers") or {})}
        orig(self, *a, **k)

    monkeypatch.setattr(TestClient, "__init__", init)
