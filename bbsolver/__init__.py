"""Simulation, analysis and independent verification."""

from .api import Machine, RunResult, run

__all__ = ["Machine", "RunResult", "run", "analyze", "prove", "score", "resume", "load", "save", "verify"]

__version__ = "0.5.0.dev0"


def __getattr__(name):
    if name in ("analyze", "prove", "score", "resume"):
        from . import analysis
        return getattr(analysis, name)
    if name in ("load", "save", "verify"):
        from . import report
        return getattr(report, name)
    raise AttributeError(name)
