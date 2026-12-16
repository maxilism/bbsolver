"""Choose readable terminal output or a stable format for scripts."""

from __future__ import annotations

import argparse
import sys
from typing import TextIO


def add_format_flags(
    parser: argparse.ArgumentParser, *, redirected: str = "JSON", tsv: bool = False
) -> None:
    """Register mutually exclusive output choices on one subcommand."""
    formats = parser.add_mutually_exclusive_group()
    default = " (default when redirected)"
    formats.add_argument("--human", action="store_true",
                         help="show a readable summary (default in a terminal)")
    formats.add_argument("--json", action="store_true",
                         help="write JSON" if redirected == "TSV" else f"write {redirected}{default}")
    if tsv or redirected == "TSV":
        formats.add_argument("--tsv", action="store_true",
                             help="write tab-separated rows" + (default if redirected == "TSV" else ""))


def use_human(args: argparse.Namespace, stream: TextIO | None = None, *, emit=None) -> bool:
    """Honor explicit choices and preserve records for programmatic callbacks."""
    if getattr(args, "human", False):
        return True
    if getattr(args, "json", False) or getattr(args, "tsv", False):
        return False
    if emit is not None:
        from . import emit as stdout_emit

        if emit is not stdout_emit:
            return False
    target = sys.stdout if stream is None else stream
    try:
        return target.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def step_count(count: int) -> str:
    """Keep exact clocks readable even when a run spans many digits."""
    return f"{count:,} step" if count == 1 else f"{count:,} steps"
