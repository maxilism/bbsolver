#!/usr/bin/env python3
"""Split a bounded batch, run one numbered shard, or merge completed shards."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import chain, islice
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

root = Path(__file__).resolve().parents[1]
if (root / "bbsolver" / "__init__.py").is_file():
    sys.path.insert(0, str(root))

from bbsolver import __version__
from bbsolver.batch import EXECUTION_BACKENDS, MAX_STEPS, _batch_size, _machines, _runs
from bbsolver.cli.batch import _backend_flags, _tables


def encode(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checksum(digest):
    return (digest.hexdigest() + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fresh(path):
    require(not os.path.lexists(path), f"{path} already exists")


def metadata(path):
    with path.open("rb") as src:
        data = src.read(4097)
    require(len(data) <= 4096, f"oversized {path.name}")
    return data


def manifest_hash(work):
    # The second file is a fixed-width index with one SHA-256 per shard.
    digest = sha256()
    for name in ("manifest.json", "inputs.sha256"):
        with (work / name).open("rb") as src:
            for block in iter(lambda: src.read(65536), b""):
                digest.update(block)
    return checksum(digest)


def split(args):
    fresh(args.work)
    require(1 <= args.rows <= sys.maxsize, "rows must be positive")
    require(0 <= args.steps <= MAX_STEPS, f"steps must be between 0 and {MAX_STEPS}")
    source = nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb")
    total = sha256()
    count = shards = 0
    with source as src, TemporaryDirectory(dir=args.work.parent) as tmp:
        stage = Path(tmp)
        lines = _tables(src)
        with (stage / "inputs.sha256").open("wb") as index:
            for first in lines:
                digest = sha256()
                with (stage / f"{shards}.txt").open("wb") as part:
                    for text in chain([first], islice(lines, args.rows - 1)):
                        count += 1
                        try:
                            next(_machines([text]))
                        except ValueError as exc:
                            raise ValueError(f"input line {count} is invalid ({exc})") from exc
                        data = text.encode("utf-8")
                        total.update(data)
                        digest.update(data)
                        part.write(data)
                index.write(checksum(digest))
                shards += 1
        spec = dict(format=1, version=__version__, steps=args.steps, undefined=args.undefined,
                    rows=args.rows, count=count, input_sha256=total.hexdigest())
        (stage / "manifest.json").write_bytes(encode(spec))
        (stage / "manifest.sha256").write_bytes(manifest_hash(stage))
        stage.rename(args.work)
    print(f"{count} records in {shards} shards" + (f" (IDs 0 to {shards - 1})" if shards else ""))


def load(work):
    stamp = manifest_hash(work)
    require(stamp == metadata(work / "manifest.sha256"), "manifest checksum mismatch")
    spec = json.loads(metadata(work / "manifest.json"))
    require(isinstance(spec, dict) and spec.get("format") == 1
            and spec.get("version") == __version__, f"expected a bbsolver {__version__} manifest")
    require(all(type(spec.get(k)) is int for k in ("format", "rows", "count", "steps"))
            and isinstance(spec.get("input_sha256"), str) and len(spec["input_sha256"]) == 64
            and spec["rows"] > 0 and spec["count"] >= 0 and 0 <= spec["steps"] <= MAX_STEPS
            and spec.get("undefined") in ("stop", "1RZ"), "invalid manifest")
    size = (spec["count"] + spec["rows"] - 1) // spec["rows"]
    require((work / "inputs.sha256").stat().st_size == 65 * size, "invalid input index")
    return spec, stamp, size


def inputs(work, index, i, count, total=None):
    """Consume fully to check the original bytes, including line endings."""
    digest = sha256()
    n = 0
    with (work / f"{i}.txt").open("rb") as src:
        for n, text in enumerate(_tables(src), 1):
            require(n <= count, f"extra input in shard {i}")
            data = text.encode("utf-8")
            digest.update(data)
            if total is not None:
                total.update(data)
            yield text
    index.seek(65 * i)
    require(n == count and checksum(digest) == index.read(65), f"shard {i} input mismatch")


def bounds(spec, i):
    offset = i * spec["rows"]
    return offset, min(spec["rows"], spec["count"] - offset)


def verify(work, spec, stamp, i, sink=None):
    directory = work / f"done-{i}"
    offset, count = bounds(spec, i)
    # Bind the results to both this manifest and this position in the stream.
    digest = sha256(stamp + encode(i))
    backends = set()
    n = 0
    with (directory / "results.jsonl").open("rb") as src:
        for n, text in enumerate(_tables(src), 1):
            data = text.encode("utf-8")
            row = json.loads(text)
            require(n <= count and isinstance(row, dict) and type(row.get("line")) is int
                    and row["line"] == offset + n, f"invalid line in shard {i}")
            require(row.get("status") in ("HALT", "STEP_LIMIT", "UNDEFINED") and data == encode(row),
                    f"invalid result in shard {i}")
            require(row.get("backend") in EXECUTION_BACKENDS, f"invalid backend in shard {i}")
            backends.add(row["backend"])
            digest.update(data)
            if sink is not None:
                sink.write(data)
    require(n == count and checksum(digest) == metadata(directory / "result.sha256"),
            f"shard {i} output mismatch")
    require(len(backends) == 1 or backends <= {"cuda", "c", "python"}, f"mixed backends in shard {i}")
    return ", ".join(sorted(backends))


def run(args):
    work, i = args.work, args.id
    spec, stamp, size = load(work)
    require(0 <= i < size, f"invalid shard ID {i}")
    batch_size = _batch_size(args.backend, args.batch_size)
    target = work / f"done-{i}"
    offset, count = bounds(spec, i)
    with (work / "inputs.sha256").open("rb") as index:
        records = inputs(work, index, i, count)
        if target.exists():
            for _ in records:
                pass
            print(f"shard {i} already complete ({verify(work, spec, stamp, i)})")
            return
        with TemporaryDirectory(dir=work) as tmp:
            stage = Path(tmp)
            results = _runs(records, spec["steps"], undefined=spec["undefined"],
                            backend=args.backend, batch_size=batch_size)
            digest = sha256(stamp + encode(i))
            backends = set()
            n = 0
            with (stage / "results.jsonl").open("wb") as out:
                for n, (backend, result) in enumerate(results, 1):
                    backends.add(backend)
                    data = encode({"line": offset + n, "backend": backend, **result.to_dict()})
                    digest.update(data)
                    out.write(data)
            require(n == count, f"wrong result count for shard {i}")
            (stage / "result.sha256").write_bytes(checksum(digest))
            try:
                stage.rename(target)
            except OSError:
                # A concurrent retry can win the rename. Keep its complete directory.
                if not target.is_dir():
                    raise
                print(f"shard {i} already complete ({verify(work, spec, stamp, i)})")
                return
    print(f"shard {i} complete ({', '.join(sorted(backends))})")


def merge(args):
    work = args.work
    fresh(args.output)
    spec, stamp, size = load(work)
    require(sum(1 for _ in work.glob("done-*")) == size, "missing or extra completed shards")
    total = sha256()
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "merged"
        with path.open("wb") as out, (work / "inputs.sha256").open("rb") as index:
            for i in range(size):
                for _ in inputs(work, index, i, bounds(spec, i)[1], total):
                    pass
                verify(work, spec, stamp, i, out)
        require(total.hexdigest() == spec.get("input_sha256"), "full input checksum mismatch")
        os.link(path, args.output)  # Publish atomically without replacing an existing file.
    print(f"merged {spec['count']} records into {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    create = modes.add_parser("split", help="create a new work directory")
    create.add_argument("file", help="batch input file or - for stdin")
    create.add_argument("work", type=Path)
    create.add_argument("--steps", type=int, required=True)
    create.add_argument("--rows", type=int, default=10000, help="tables per shard (default 10000)")
    create.add_argument("--undefined", choices=("stop", "1RZ"), default="stop")
    create.set_defaults(action=split)
    worker = modes.add_parser("run", help="complete one shard or verify an existing result")
    worker.add_argument("work", type=Path)
    worker.add_argument("id", type=int, help="zero-based shard ID")
    _backend_flags(worker)
    worker.set_defaults(action=run)
    collect = modes.add_parser("merge", help="verify all shards and write a new JSON Lines file")
    collect.add_argument("work", type=Path)
    collect.add_argument("output", type=Path)
    collect.set_defaults(action=merge)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, OSError, RuntimeError, MemoryError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
