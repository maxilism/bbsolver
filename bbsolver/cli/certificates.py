"""Shared file arguments for certificate discovery and replay."""

import argparse
import os
from pathlib import Path


class _CertificatePath(argparse.Action):
    """Keep one input path even when options precede the positional arguments."""

    def __call__(self, parser, namespace, value, option_string=None):
        if value is None:
            return
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "supply the certificate file only once")
        setattr(namespace, self.dest, value)


def add_certificate_input(parser, description, *, dest="file", path_type=Path, required=True):
    """Accept a positional path or --certificate FILE, rejecting duplicates."""
    source = parser.add_mutually_exclusive_group(required=required)
    source.add_argument(dest, nargs="?", action=_CertificatePath, type=path_type,
                        metavar="FILE", help=description)
    source.add_argument("--certificate", dest=dest, action=_CertificatePath, type=path_type,
                        metavar="FILE", help="read the certificate from FILE")


def require_new_output(path):
    """Fail before discovery when the destination is already occupied."""
    if os.path.lexists(path):
        raise ValueError(f"certificate output already exists at {path}")


def read_certificate(path, limit):
    """Read at most one byte beyond the format limit so the checker can reject excess data."""
    if not path.is_file():
        raise ValueError("supply a regular certificate file")
    with path.open("rb") as stream:
        return stream.read(limit + 1)
