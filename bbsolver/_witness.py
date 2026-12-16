"""Read bounded JSON receipts and publish complete proofs without overwriting files."""

import json
import os
import tempfile
from pathlib import Path


def publish(path, data):
    """Only link the complete, checked file into place. An existing name always wins."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temp.close()
            os.unlink(name)
            raise
    try:
        os.link(name, path)
    finally:
        os.unlink(name)


def _pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def read_json(path, limit=65536):
    if not path.is_file():
        raise ValueError("supply a regular receipt file")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit or not data.isascii():
        raise ValueError(f"expected at most {limit} bytes of ASCII JSON")
    try:
        return json.loads(data.decode("ascii"), object_pairs_hook=_pairs)
    except RecursionError as exc:
        raise ValueError("receipt nesting too deep") from exc
