"""Translate-and-repeat nonhalting certificates on a blank tape with 2–10 symbols."""

from ..api import Machine
from .checker import check, check_local
from .model import Bounds, Result

__all__ = ["Bounds", "Result", "detect", "check", "check_local"]


def detect(table: str | Machine, start: str = "A", *, bounds: Bounds = Bounds()) -> Result:
    """Look for a verified outward drift. UNKNOWN carries no conclusion."""
    from .detector import detect as search

    return search(table, start, bounds=bounds)
