"""Acceptance fixtures live in _stack.py (a uniquely named module the tests import from)."""

from _stack import stack  # noqa: F401  (session fixture: the Compose stack)
