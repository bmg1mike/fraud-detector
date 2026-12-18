"""TEST-ONLY: set the served model versions in the runtime config directly.

Production code changes ``active_model_version`` / ``shadow_model_version`` only through the
governed lifecycle in ``fraud.model.registry`` (the ``fraud models ...`` CLI), which passes
``_governed=True`` to ``ConfigStore.publish``; a plain publish of those keys is refused. Tests
use this helper to put a model in service quickly. It is not a CLI path, and nothing under
``src/`` may import it (tests/integration/test_model_lifecycle.py checks the flag's call sites).
"""

from __future__ import annotations

from typing import Any

from fraud.config import RuntimeConfig
from fraud.runtime_config import ConfigStore


def publish_model_versions(
    store: ConfigStore,
    changes: dict[str, Any],
    changed_by: str = "tester",
    reason: str = "test setup",
) -> RuntimeConfig:
    return store.publish(changes, changed_by, reason, _governed=True)
