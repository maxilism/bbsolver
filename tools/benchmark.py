#!/usr/bin/env python3
"""Compare bounded batch runs with the Python reference.

Run --workload mixed and --workload scan in separate processes to measure
each first call. Compiler and device caches may persist between runs. Copy
this script outside the source tree to benchmark an installed package.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns


TIMING = (
    "Wall time includes run_batch and collecting all results. "
    "Table generation, parsing and equality checks are excluded. "
    "First is the first call per workload in this process. Caches may persist. "
    "Rates use the warm median and count only executed transitions."
)


def tables(name, size, seed):
    """Generate a repeatable sequence of binary tables with one to four states."""
    rng = random.Random(seed)
    for i in range(size):
        live = "ABCD"[:1 + i % 4]
        # A scan moves in one direction for the full budget. Mixed machines
        # can turn around, reach an explicit halt or hit a missing slot.
        direction = rng.choice("LR") if name == "scan" else None
        targets = live if direction else live + "Z-"

        def instruction():
            dest = rng.choice(targets)
            if dest == "-":
                return "---"
            return rng.choice("01") + (direction or rng.choice("LR")) + dest

        yield "_".join(instruction() + instruction() for _ in live)


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def measure(run_batch, machines, args, backend, batch_size, reference):
    samples = []
    for trial in range(args.repeat + 1):
        start = perf_counter_ns()
        results = list(run_batch(machines, args.steps, backend=backend, batch_size=batch_size))
        samples.append((perf_counter_ns() - start) / 1e9)

        if len(results) != len(machines):
            raise ValueError(f"{backend} returned {len(results)} results for {len(machines)} machines")
        if reference is None:
            reference = results  # The first backend is always Python.
        for i, (actual, expected) in enumerate(zip(results, reference)):
            if actual != expected:
                raise ValueError(
                    f"{backend} call {trial + 1} disagrees with Python on row {i + 1} "
                    f"({machines[i].to_text()}). Expected {expected!r}, got {actual!r}"
                )
        del results  # Keep deallocation of the previous list outside the next timing.

    elapsed = median(samples[1:])
    if elapsed <= 0:
        raise ValueError("timing resolution too low. Increase --size or --steps")
    timing = {
        "backend": backend,
        "batch_size": batch_size,
        "first_seconds": samples[0],
        "warm_seconds": samples[1:],
        "median_seconds": elapsed,
        "machines_per_second": len(machines) / elapsed,
        "steps_per_second": sum(r.steps for r in reference) / elapsed,
    }
    if backend == "cuda":
        from bbsolver._batch_cuda import device_name

        timing["device"] = device_name()
    elif backend.startswith("jax-"):
        import jax

        timing["jax_version"] = jax.__version__
        timing["device"] = jax.local_devices(backend=backend[4:])[0].device_kind
    return timing, reference


def benchmark(args):
    root = Path(__file__).absolute().parent.parent
    if (root / "bbsolver" / "__init__.py").is_file():
        sys.path.insert(0, str(root))
    from bbsolver import Machine, __version__
    from bbsolver.batch import MAX_BATCH_SIZE, _batch_size, run_batch

    widths = {}
    for backend in args.backends:
        size = args.batch_size
        if size is not None and "cuda" in args.backends and backend != "cuda":
            size = min(size, MAX_BATCH_SIZE)
        widths[backend] = _batch_size(backend, size)

    report = {
        "bbsolver": __version__,
        "python": platform.python_version(),
        "host": f"{platform.system()} {platform.machine()}",
        "timing": TIMING,
        "parameters": vars(args),
        "reference": "python",
        "workloads": [],
    }
    workloads = ("mixed", "scan") if args.workload == "both" else (args.workload,)
    for name in workloads:
        codes = list(tables(name, args.size, args.seed))
        machines = [Machine(code) for code in codes]
        reference = None
        timings = []
        for backend in args.backends:
            timing, reference = measure(run_batch, machines, args, backend, widths[backend], reference)
            timings.append(timing)
        if name == "scan" and any(
            r.status != "STEP_LIMIT" or r.steps != args.steps or abs(r.head) != args.steps
            for r in reference
        ):
            raise ValueError("a unidirectional scan failed to reach the expected limit")
        report["workloads"].append({
            "name": name,
            "input_sha256": digest(codes),
            "result_sha256": digest([r.to_dict() for r in reference]),
            "executed_steps": sum(r.steps for r in reference),
            "statuses": dict(Counter(r.status for r in reference)),
            "timings": timings,
        })
    report["all_calls_match"] = True
    return report


def display(report):
    print(f"bbsolver {report['bbsolver']}  Python {report['python']}  {report['host']}")
    print(TIMING)
    p = report["parameters"]
    print(f"size={p['size']}  steps={p['steps']}  seed={p['seed']}  warm repeats={p['repeat']}")
    for data in report["workloads"]:
        counts = "  ".join(f"{key}={n}" for key, n in sorted(data["statuses"].items()))
        print(f"\n{data['name']}  {data['executed_steps']:,} executed steps  {counts}")
        print("Input SHA-256 ", data["input_sha256"])
        print("Result SHA-256", data["result_sha256"])
        print("Backend      Batch   First (ms)   Warm median (ms)    Machines/s        Steps/s")
        for t in data["timings"]:
            device = f"  {t['device']}" if "device" in t else ""
            if "jax_version" in t:
                device = f"  JAX {t['jax_version']} on {t['device']}"
            print(f"{t['backend']:<10} {t['batch_size']:>7} {t['first_seconds']*1000:12.3f} "
                  f"{t['median_seconds']*1000:18.3f} {t['machines_per_second']:13,.1f} "
                  f"{t['steps_per_second']:14,.1f}{device}")
    print("\nAll calls matched the Python reference in input order.")


def backends(text):
    names = [name.strip() for name in text.split(",")]
    allowed = ("python", "c", "cuda", "jax-cpu", "jax-gpu", "jax-tpu")
    if any(name not in allowed for name in names):
        raise argparse.ArgumentTypeError("choose comma-separated names from " + ", ".join(allowed))
    return list(dict.fromkeys(["python", *names]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--backends", type=backends, default="python,c",
                        help="comma-separated python,c,cuda,jax-cpu,jax-gpu,jax-tpu. Python always runs first")
    parser.add_argument("--workload", choices=("both", "mixed", "scan"), default="both",
                        help="random tables with early stops or unidirectional scans")
    parser.add_argument("--size", type=int, default=128, help="machines per workload")
    parser.add_argument("--batch-size", type=int,
                        help="override backend defaults. Widths over 4096 apply only to CUDA")
    parser.add_argument("--steps", type=int, default=1024, help="transition limit per machine")
    parser.add_argument("--seed", type=int, default=1729, help="table generation seed")
    parser.add_argument("--repeat", type=int, default=3, help="timed repetitions after the first call")
    parser.add_argument("--json", action="store_true", help="emit a JSON report with all timing samples")
    args = parser.parse_args()
    if args.size < 1 or args.repeat < 1:
        parser.error("--size and --repeat must be positive")
    if args.steps < 0:
        parser.error("--steps must be nonnegative")
    try:
        report = benchmark(args)
    except (ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
