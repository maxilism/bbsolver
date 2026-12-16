"""Simulate a binary machine by reusing exact block crossings.

Until the head leaves a block it reads only that block. Its contents X,
entry state q and entry side s therefore determine the exit side, state,
new contents and exact elapsed time. We simulate the smallest blocks
literally and follow crossings of the two halves at each larger scale.

The two implementations use different grids. ``run_accel`` calls
``csrc/hl_sim.c``, which manages its own stack, collects unused blocks
and can move the grid when the head lingers at a boundary. ``PyAccel``
uses recursion and a dictionary, with a fixed grid and different defaults
for block size and offset. It also works without a C compiler.

Only ``verify`` can promote a claim to HALT or NH_CYCLER, after literal
replay by ``csrc/nh_certcheck.c`` or ``nhcheck.py``. A claim beyond the
replay cap keeps its _UNVERIFIED suffix even if the two simulators agree.
UNKNOWN means the search exhausted a budget without reaching a conclusion.

As in ``decide``, the tape starts blank, the table has at most eight
states and an undefined slot ``---`` acts as ``1RZ``.
"""
import math
import subprocess
import time

from . import _cbuild, nhcheck

DEFAULT_REPLAY_CAP = 2 * 10 ** 12          # upper limit for literal replay in C
MAX_STEPS = 2 ** 127                       # largest step budget of the compiled simulator (default 10^30)
PY_REPLAY_CAP = 2 * 10 ** 8                # lower replay limit when using Python


class Budget(Exception):
    """PyAccel ran out of steps, time or memory before reaching a result."""


class _Cycle(Exception):
    def __init__(self, t0, t1):
        super().__init__(t0, t1)
        self.t0, self.t1 = t0, t1


class _Returns:
    """Brent's cycle detector at the fixed boundary between two half blocks."""

    def __init__(self):
        self.snapshot = None
        self.count = 0
        self.power = 1

    def observe(self, left, right, which, entry, state, clock):
        # The exterior is untouched until we exit the whole block. Equal
        # contents, head position and state therefore imply a global repeat.
        cfg = (left, right, which, entry, state)
        if self.snapshot == cfg:
            raise _Cycle(self.time, clock)
        self.count += 1
        if self.count == self.power:
            self.snapshot, self.time = cfg, clock
            self.count = 0
            self.power *= 2


class PyAccel:
    """Simulate recursively on a fixed grid.

    ``run()`` returns a dictionary with a verdict and its observations.
    HALT gives steps and ones, NH_CYCLER gives two times t0 and t1,
    and UNKNOWN gives the step count reached and a reason for stopping.
    """

    def __init__(self, table, start, block=6, offset=1, max_nodes=3_000_000, max_memo=3_000_000):
        self.m = nhcheck.parse(table)
        if not isinstance(start, str) or len(start) != 1 or not 0 <= ord(start)-65 < len(self.m):
            raise ValueError("expected a live start state")
        self.start = ord(start) - 65
        if not 1 <= block <= 16 or not 0 <= offset < block:
            raise ValueError("bad block size or offset")
        self.B, self.off = block, offset
        self.max_nodes, self.max_memo = max_nodes, max_memo
        self.ids = {}            # (level, left, right) or (0, content) -> id
        self.kids = []           # id -> (left, right) or content
        self.memo = {}           # (id, state, side) -> (id', state', exit, steps)
        self.clock = 0
        self.deadline = None
        self.max_steps = None
        self.ticks = 0

    # Equal blocks share an ID, so an ID suffices for the tape part of a cache key.
    def _mk(self, key):
        i = self.ids.get(key)
        if i is None:
            if len(self.kids) >= self.max_nodes:
                raise Budget("memory")
            i = self.ids[key] = len(self.kids)
            self.kids.append(key[1] if key[0] == 0 else (key[1], key[2]))
        return i

    def _blank(self, lev):
        node = self._mk((0, 0))
        for j in range(1, lev + 1):
            node = self._mk((j, node, node))
        return node

    # At level zero we may also start in the interior of a block.
    def _base(self, w, q, pos):
        """Return (new contents, state, exit, steps) for one block.

        Exit codes 0, 1 and 2 mean left, right and halt. A confined loop
        raises _Cycle with two visit times relative to entry.
        """
        m, B = self.m, self.B
        bound = len(m) * B * (1 << B) + 1          # one more than the number of local configurations
        seen = None
        t = 0
        while True:
            if seen is not None:
                cfg = (w, q, pos)
                if cfg in seen:
                    raise _Cycle(seen[cfg], t)
                seen[cfg] = t
            bit = w >> pos & 1
            nw, d, nq = m[q][bit]
            w = (w & ~(1 << pos)) | (nw << pos)
            pos += d
            t += 1
            if nq < 0:
                return w, q, 2, t
            q = nq
            if pos < 0:
                return w, q, 0, t
            if pos >= B:
                return w, q, 1, t
            if seen is None and t > bound:
                seen = {}                          # A repeat is certain. Find two times that witness it.

    # Compose crossings of the two halves until the head leaves the parent.
    def _trans(self, nid, lev, q, side):
        # Even a cache hit advances the clock. Check before every crossing.
        if self.max_steps is not None and self.clock >= self.max_steps:
            raise Budget("steps")
        if self.ticks & 1023 == 0 and self.deadline is not None and time.monotonic() >= self.deadline:
            raise Budget("time")
        self.ticks += 1
        key = (nid, q, side)
        r = self.memo.get(key)
        if r is not None:
            self.clock += r[3]
            return r
        if lev == 0:
            base_clock = self.clock
            try:
                w, q2, ex, st = self._base(self.kids[nid], q, self.B - 1 if side else 0)
            except _Cycle as c:
                raise _Cycle(base_clock + c.t0, base_clock + c.t1) from None
            self.clock += st
            r = (self._mk((0, w)), q2, ex, st)
        else:
            left, right = self.kids[nid]
            which = entry = side
            steps = 0
            returns = _Returns()
            while True:
                cn, q, ex, st = self._trans(right if which else left, lev - 1, q, entry)
                if which:
                    right = cn
                else:
                    left = cn
                steps += st
                if ex == 2 or ex == which:
                    break
                which, entry = 1 - which, 1 - ex
                returns.observe(left, right, which, entry, q, self.clock)
            r = (self._mk((lev, left, right)), q, ex, steps)
        if len(self.memo) >= self.max_memo:
            self.memo.clear()
        self.memo[key] = r
        return r

    def _ones(self, nid, lev, cache):
        if lev == 0:
            return bin(self.kids[nid]).count("1")
        if nid not in cache:
            left, right = self.kids[nid]
            cache[nid] = self._ones(left, lev - 1, cache) + self._ones(right, lev - 1, cache)
        return cache[nid]

    def run(self, max_steps=None, seconds=None):
        """Run from blank. A crossing may pass max_steps before the next check."""
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("max_steps must be a positive integer")
        self.clock = self.ticks = 0
        self.max_steps = max_steps
        self.deadline = None if seconds is None else time.monotonic() + seconds
        try:
            return self._run()
        except _Cycle as c:
            # A cycle inside a leaf raises before _base returns its duration.
            self.clock = c.t1
            return dict(verdict="NH_CYCLER", t0=c.t0, t1=c.t1, steps=self.clock)
        except Budget as b:
            return dict(verdict="UNKNOWN", steps=self.clock, reason=str(b))
        except RecursionError:
            return dict(verdict="UNKNOWN", steps=self.clock, reason="depth")

    def _run(self):
        w, q, ex, st = self._base(0, self.start, self.off)
        self.clock = st
        if ex == 2:
            return dict(verdict="HALT", steps=st, ones=bin(w).count("1"))
        leaf, lev = self._mk((0, w)), 1
        left, right = (leaf, self._blank(0)) if ex == 1 else (self._blank(0), leaf)
        which, entry = ex, 1 - ex
        returns = _Returns()
        while True:
            if lev > 200:
                raise Budget("depth")
            cn, q, ex, _ = self._trans(right if which else left, lev - 1, q, entry)
            if which:
                right = cn
            else:
                left = cn
            if ex == 2:
                root = self._mk((lev, left, right))
                return dict(verdict="HALT", steps=self.clock, ones=self._ones(root, lev, {}))
            if ex == which:                           # Extend the root with a blank half on the exit side.
                node = self._mk((lev, left, right))
                left, right = (node, self._blank(lev)) if ex == 1 else (self._blank(lev), node)
                lev += 1
                which, entry = ex, 1 - ex
                returns = _Returns()
            else:
                which, entry = 1 - which, 1 - ex
                returns.observe(left, right, which, entry, q, self.clock)


def have_c():
    return _cbuild.have_compiler()


def run_accel(table, start, *, max_steps=None, seconds=None, mem_mib=64, block=8, offset=None,
              recenter=True, force_recenter=None):
    """Run the C simulator and return its claim for independent checking.

    The dictionary contains verdict, steps, the checker input vline and
    the statistics in stats. HALT adds ones and NH_CYCLER adds t0 and t1.
    For UNKNOWN the simulator may also report the state, head and number
    of ones at the stopping point in at_stop.
    """
    nhcheck.parse(table)
    if not isinstance(start, str) or len(start) != 1 or not 0 <= ord(start)-65 <= table.count("_"):
        raise ValueError("expected a live start state")
    if type(mem_mib) is not int or not 16 <= mem_mib < 2**31:
        raise ValueError("memory budget must be at least 16 MiB and less than 2^31 MiB")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("max_steps must be a positive integer")
    if seconds is not None and not (math.isfinite(seconds) and seconds >= 0.001):
        raise ValueError("expected a finite time budget of at least 0.001 seconds")
    if type(block) is not int or not 1 <= block <= 16:
        raise ValueError("block size must be 1..16")
    if offset is not None and (type(offset) is not int or not 0 <= offset < block):
        raise ValueError("expected an offset within a block")
    exe, _ = _cbuild.build("hl_sim.c")
    cmd = [str(exe), "-b", str(block), "-m", str(int(mem_mib))]
    if offset is not None:
        cmd += ["-o", str(offset)]
    if max_steps is not None:
        cmd += ["-T", str(min(int(max_steps), MAX_STEPS))]
    if seconds is not None:
        cmd += ["-s", f"{float(seconds):.3f}"]
    if not recenter:
        cmd.append("-R")
    if force_recenter:
        cmd += ["-F", str(int(force_recenter))]
    proc = subprocess.run(cmd + [table, start], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"hl_sim failed (exit {proc.returncode}): {proc.stderr.strip()[:300]}")
    return parse_output(proc.stdout)


def parse_output(text):
    res = dict(verdict="UNKNOWN", stats={})
    for line in text.splitlines():
        if line.startswith("V\t"):
            f = line.split("\t")
            res["vline"] = line
            res["verdict"] = f[3]
            if f[3] == "HALT":
                res["steps"], res["ones"] = int(f[4]), int(f[5])
            elif f[3] == "NH_CYCLER":
                res["t0"], res["t1"] = int(f[4]), int(f[5])
                res["steps"] = res["t1"]
            else:
                res["steps"] = int(f[4])
        elif line.startswith("# at_stop "):
            kv = dict(x.split("=", 1) for x in line[10:].split())
            res["at_stop"] = dict(state=kv["state"], head=int(kv["head"]), ones=int(kv["ones"]))
        elif line.startswith("# stop="):
            res["stats"] = dict(x.split("=", 1) for x in line[2:].split())
    if "vline" not in res:
        raise RuntimeError("hl_sim produced no verdict line")
    return res


def replay_check(vline, checker="c"):
    """Return whether an independent checker accepts the verdict line."""
    if checker == "py" or not have_c():
        return next(iter(nhcheck.check_stream([vline + "\n"])))[0] == "OK"
    exe, _ = _cbuild.build("nh_certcheck.c")
    proc = subprocess.run([str(exe)], input=vline + "\n", capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"certificate checker crashed (exit {proc.returncode})")
    return proc.returncode == 0 and proc.stdout.rstrip("\r\n") == "OK" + vline[1:]


def verify(table, start, res, *, replay_cap=DEFAULT_REPLAY_CAP, xcheck_seconds=600, checker="c"):
    """Check a claim and return a dictionary with verdict, args, check and note.

    HALT and NH_CYCLER require literal replay. Beyond the cap the verdict
    remains HALT_UNVERIFIED or NH_CYCLER_UNVERIFIED. The check field then
    records 'none' if we skip the Python comparison, 'xcheck:inconclusive'
    if it exhausts its budget, or 'xcheck:agree' if both find a cycle or
    agree on the halting time and population. A rejected replay or a
    disagreement raises RuntimeError.
    """
    v = res["verdict"]
    if v == "UNKNOWN":
        reason = res.get("reason") or res.get("stats", {}).get("stop", "")
        return dict(verdict="UNKNOWN", args=[str(res.get("steps", 0))], check="none", note=reason)
    if v == "HALT":
        args, last = [str(res["steps"]), str(res["ones"])], res["steps"]
    elif v == "NH_CYCLER":
        args, last = [str(res["t0"]), str(res["t1"])], res["t1"]
    else:
        raise ValueError(f"unexpected verdict {v!r}")
    vline = "\t".join(["V", table, start, v] + args)
    if checker == "py" or not have_c():
        checker, replay_cap = "py", min(replay_cap, PY_REPLAY_CAP)
    if last <= replay_cap:
        if replay_check(vline, checker):
            return dict(verdict=v, args=args, check="replay", note="")
        raise RuntimeError(f"the literal checker REJECTED the accelerated simulator's claim: {vline}")
    check = "none"
    if xcheck_seconds:
        other = PyAccel(table, start).run(seconds=xcheck_seconds)
        if other["verdict"] == "UNKNOWN":
            check = "xcheck:inconclusive"
        elif v == "HALT" and other["verdict"] == "HALT" and (other["steps"], other["ones"]) == (res["steps"], res["ones"]):
            check = "xcheck:agree"
        elif v == "NH_CYCLER" and other["verdict"] == "NH_CYCLER":
            check = "xcheck:agree"            # The same cycle can have several witness pairs.
        else:
            raise RuntimeError(f"accelerated simulators DISAGREE on {table} {start}: {vline} vs {other}")
    return dict(verdict=v + "_UNVERIFIED", args=args, check=check,
                note=f"exceeds the literal replay cap of {replay_cap} steps")


def add_subparser(modes):
    from .cli.display import add_format_flags

    p = modes.add_parser(
        "accel", help="simulate one machine by reusing block crossings",
        description="Run a binary machine on blank tape with 1RZ for missing instructions. "
                    "HALT and NH_CYCLER require independent replay, while an unverified "
                    "result is a lead and UNKNOWN leaves halting open.",
    )
    p.add_argument("table", help="compact binary table with up to 8 states")
    p.add_argument("--start", default="A", help="initial live state (default A)")
    p.add_argument("--seconds", type=float, default=60.0, help="simulation time budget in seconds (default 60)")
    p.add_argument("--max-steps", type=int, default=None,
                   help="positive threshold checked between block crossings, so a crossing can "
                        "exceed it. Use run --steps for a strict limit")
    p.add_argument("--mem-mib", type=int, default=64, help="native memory budget in MiB (default 64)")
    p.add_argument("--block", type=int, default=None,
                   help="base block size in cells (default 8 in C, 6 in Python)")
    engine = p.add_mutually_exclusive_group()
    engine.add_argument("--python", action="store_true", help="use Python for simulation and replay")
    engine.add_argument("--native", action="store_true", help="require native simulation and replay")
    p.add_argument("--replay-cap", type=int, default=DEFAULT_REPLAY_CAP,
                   help=f"maximum steps for literal replay (default {DEFAULT_REPLAY_CAP:,} in C, "
                        f"at most {PY_REPLAY_CAP:,} in Python)")
    p.add_argument("--xcheck-seconds", type=float, default=600.0,
                   help="seconds for a second simulation of native claims beyond the replay cap (0 to skip)")
    add_format_flags(p)


def _accel_summary(args, res, out, engine, seconds):
    from .cli.display import step_count

    verdict = out["verdict"]
    steps = res["steps"]
    threshold = args.max_steps
    if engine == "c" and threshold is not None:
        threshold = min(threshold, MAX_STEPS)

    if verdict == "UNKNOWN":
        lines = [f"UNKNOWN  {step_count(steps)} simulated, halting remains open"]
        reason = out["note"]
        if reason == "steps":
            threshold = threshold or 10**30  # Native default when --max-steps is omitted.
            if steps > threshold:
                stop = f"A block crossing passed the {threshold:,}-step threshold"
            else:
                stop = f"Reached the {threshold:,}-step threshold between block crossings"
        else:
            stop = {
                "time": f"Reached the time limit of {args.seconds:g} s (--seconds)",
                "memory": "Reached the memory limit",
                "depth": "Reached the maximum block depth",
            }.get(reason, reason or "No stop reason available")
            if reason == "memory" and engine == "c":
                stop += f" of {args.mem_mib:,} MiB (--mem-mib)"
        lines.append(f"Stopped    {stop}")
        if "at_stop" in res:
            end = res["at_stop"]
            lines.append(f"Final      state {end['state']}   head {end['head']}   ones {end['ones']:,}")
    else:
        checked = out["check"] == "replay"
        if res["verdict"] == "HALT":
            summary = f"{step_count(steps)}   ones {res['ones']:,}"
            conclusion = "confirmed the halt"
        else:
            repeat = "Repeated configuration" if checked else "Possible repeat"
            summary = f"{repeat} at steps {res['t0']:,} and {res['t1']:,}"
            conclusion = "proved the machine runs forever"
        lines = [f"{verdict}  {summary}"]
        if checked:
            lines.append(f"Checked    Independent literal replay {conclusion}")
        else:
            cap = min(args.replay_cap, PY_REPLAY_CAP) if engine == "python" else args.replay_cap
            lines.append(f"Replay     Claim exceeds the literal replay cap of {step_count(cap)}")
            evidence = {
                "none": "No second simulation ran",
                "xcheck:agree": "The second simulator agrees",
                "xcheck:inconclusive": "The second simulation was inconclusive",
            }[out["check"]]
            lines.append(f"Lead only  {evidence}")

    if threshold is not None and steps > threshold and out["note"] != "steps":
        lines.append(f"Threshold  A block crossing passed the {threshold:,}-step threshold")
    lines.append(f"Start      state {args.start} on blank tape, using 1RZ for missing instructions")
    elapsed = f"{seconds:.3f} s" if seconds else "under 1 ms"
    lines.append(f"Backend    {engine}   elapsed {elapsed}")
    return "\n".join(lines)


def run_cli(args, emit):
    from .cli.display import use_human
    from .decide import TABLE_RE
    if not TABLE_RE.fullmatch(args.table):
        raise ValueError("accel needs a 2-symbol table with states A..H")
    if not 16 <= args.mem_mib < 2**31:
        raise ValueError("expected --mem-mib of at least 16 and below 2^31")
    if not math.isfinite(args.seconds) or args.seconds < 0.001:
        raise ValueError("expected --seconds of at least 0.001")
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("expected a positive --max-steps")
    if args.replay_cap < 0 or not (math.isfinite(args.xcheck_seconds) and args.xcheck_seconds >= 0):
        raise ValueError("replay and comparison budgets must be nonnegative")
    if args.block is not None and not 1 <= args.block <= 16:
        raise ValueError("expected a block size of 1 to 16")
    t0 = time.time()
    res = None
    if not args.python and (args.native or have_c()):
        try:
            res = run_accel(args.table, args.start, max_steps=args.max_steps, seconds=args.seconds,
                            mem_mib=args.mem_mib, block=args.block or 8)
        except _cbuild.BuildError:
            if args.native:
                raise
    if res is None:
        engine = "python"
        options = {"block": args.block, "offset": args.block // 2} if args.block else {}
        sim = PyAccel(args.table, args.start, **options)
        res = sim.run(max_steps=args.max_steps, seconds=args.seconds)
        out = verify(args.table, args.start, res, replay_cap=args.replay_cap,
                     xcheck_seconds=0, checker="py")
    else:
        engine = "c"
        out = verify(args.table, args.start, res, replay_cap=args.replay_cap,
                     xcheck_seconds=args.xcheck_seconds)
    seconds = round(time.time() - t0, 3)
    if use_human(args, emit=emit):
        print(_accel_summary(args, res, out, engine, seconds))
        return
    emit(dict(table=args.table, start=args.start, verdict=out["verdict"], args=out["args"], check=out["check"],
              note=out["note"], engine=engine, steps_simulated=str(res.get("steps", 0)),
              seconds=seconds))
