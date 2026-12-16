"""Staged deep runs of open (table, start) cases, with the simulation method chosen per case.

    bbsolver deep cases.tsv --out RUNDIR --stages 1e10 1e11 1e12 --jobs 8

Input: one case per line, ``idx <TAB> table <TAB> start [<TAB> family]`` or plain ``TABLE START`` lines (the
index is then the line number).  Blank tape, 2 symbols, at most 8 states.

For every case a probe first runs the literal decider (``csrc/nh_decide.c``: halting, cyclers and translated
cyclers on a bounded tape window) for a short while, then the accelerated simulator (``accel``).  If that advances
at least ``--accel-factor`` times faster than literal simulation on this machine, later stages use it; otherwise
they use the literal decider.  The accelerated simulator finds halts and confined cycles only; it cannot prove
that a counter or a translated cycler runs for ever, which is why the literal decider stays in the loop.
A stage budget is a number of literal steps: the literal method runs that many steps, the accelerated method runs
for as long as the literal one would need (and usually gets much further).  A case moves to the next stage only
while it is UNKNOWN. With --trace-seconds, run a separately bounded proposal and replay
after the probe. Saved proofs and attempts live in traces/ and trace-results.tsv.
Native results.tsv keeps its original format and semantics.

Files in RUNDIR (the layout of earlier deep runs, so the same harvesting scripts work):
    results.tsv   append-only, flushed and synced per line:
                  idx, budget, wall seconds, then a verdict line  V table start verdict args...  followed by
                  m=<method that produced the line> and c=<check>.  budget 0 is the probe, whose line also
                  carries next=<method chosen for the stages>.
    status.json   progress snapshot, rewritten every 30 s
    DONE          written when every stage has finished for every case (not written if a case failed with a tool
                  error: such a case has no line, is counted under "no_result" and is tried again on restart)
Restart-safe: a (case, stage) already in results.tsv is skipped.  A run that is in progress when the process
stops is not saved and starts again from step 0.  A stored line is reused only for the case it was computed for:
a run directory whose lines name another table or start under the same index (an edited or different case list)
is refused.

What a line is worth:
    HALT / NH_CYCLER / NH_TC with c=replay   the independent literal checker replayed the claim: certified
    NH_GRAPH with c=graph                    no halting transition is reachable (checked by the same checker)
    *_UNVERIFIED                             beyond the replay cap; c=xcheck:agree means the second, independently
                                             written accelerated simulator gave the same numbers.  A lead only.
    UNKNOWN                                  nothing claimed (args: steps reached, ...)
    ERROR                                    a tool failed or two tools contradicted each other; look at it
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import _cbuild, accel
from .decide import TABLE_RE

CONTROL = ("1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA", "A", 47176870, 4098)
PROBE_RAW_STEPS = 10 ** 8                 # literal steps of the probe's first pass (at most the first stage)
#: stop reasons of the accelerated simulator after which it is not tried again: out of memory, tree too deep,
#: or its own step ceiling of about 1e30 reached (a regular non-halting run that only a decider can settle)
GIVE_UP = ("memory", "depth", "steps")


def read_cases(path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.replace(" ", "\t").split("\t")
            p = [x for x in p if x != ""]
            ti = next((i for i, x in enumerate(p) if TABLE_RE.fullmatch(x)), None)
            if ti is None or ti + 1 >= len(p) or len(p[ti + 1]) != 1 or not 0 <= ord(p[ti + 1]) - 65 <= p[ti].count("_"):
                raise ValueError(f"{path}:{n}: expected 'idx <TAB> table <TAB> start' or 'TABLE START'")
            idx = p[0] if ti > 0 else f"{n:05d}"
            cases.append((idx, p[ti], p[ti + 1], p[ti + 2] if ti + 2 < len(p) else ""))
    if len({c[0] for c in cases}) != len(cases):
        raise ValueError(f"{path}: case indices are not unique")
    return cases


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("duplicate JSON field")
    return fields


def prioritize_cases(cases, path):
    """Order intact cases by their strongest live blank-tape observation."""
    from .discovery import priority

    # Case IDs already include original line numbers for unlabelled inputs.
    # Index only requested pairs so a large scan can serve a small case list.
    cases = list(cases)
    scores = {(table, start): (0, 0, 0, 0) for _, table, start, _ in cases}
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_fields)
                key = row["table"], row["start"]
                if not all(isinstance(field, str) and field for field in key):
                    raise ValueError("expected table and start strings")
                if row["scope"] != "blank" or row["undefined"] not in ("stop", "1RZ"):
                    raise ValueError("expected a blank scan with a known missing-slot policy")
                status = row["status"]
                if status not in ("STEP_LIMIT", "SPAN_LIMIT", "HALT", "UNDEFINED"):
                    raise ValueError("unknown scan status")
                score = priority(row)
                if any(type(n) is not int or n < 0 for n in score):
                    raise ValueError("expected nonnegative integer counts")
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: invalid scan row ({exc})") from exc
            if key in scores and status in ("STEP_LIMIT", "SPAN_LIMIT") and row["signal"] != "none":
                scores[key] = max(scores[key], score)

    return sorted(cases, key=lambda case: scores[case[1], case[2]], reverse=True)


def _step_count(value, name, minimum=1):
    """Parse decimal and scientific notation exactly, checking before conversion to int."""
    from decimal import Decimal, InvalidOperation

    # A stage may use nh_decide.c even after an accelerated probe. Its
    # literal counter is a signed int64_t. Zero is reserved for probes.
    maximum = (1 << 63) - 1
    try:
        count = Decimal(str(value))
        if count.is_finite() and minimum <= count <= maximum and count == count.to_integral_value():
            return int(count)
    except InvalidOperation:
        pass
    raise ValueError(f"{name} must be an integer in {minimum}..{maximum}")


# Native receipts carry the check immediately after the method, followed by
# next=... on probes. A case ID or tool diagnostic can itself look like a tag.
_CERTIFIED = {"HALT": "c=replay", "NH_CYCLER": "c=replay", "NH_TC": "c=replay", "NH_GRAPH": "c=graph"}
_UNVERIFIED = ("c=none", "c=xcheck:agree", "c=xcheck:inconclusive")


def _valid_receipt(p):
    """Check the native record format. This checks labels, not the underlying proof."""
    if len(p) < 9 or not p[0] or p[3] != "V":
        return False
    try:
        if str(int(p[1])) != p[1] or p[1].startswith("-") or not 0 <= float(p[2]) < math.inf:
            return False
    except ValueError:
        return False
    if not TABLE_RE.fullmatch(p[4]) or len(p[5]) != 1 or not 0 <= ord(p[5]) - 65 <= p[4].count("_"):
        return False
    if p[1] == "0":
        if p[-1] not in ("next=raw", "next=accel") or p[-3] not in ("m=probe:raw", "m=probe:accel"):
            return False
        args, check = p[7:-3], p[-2]
    else:
        if p[-2] not in ("m=raw", "m=accel") and not p[-2].startswith("m=accel:"):
            return False
        args, check = p[7:-2], p[-1]
    verdict = p[6]
    if verdict == "ERROR":
        return check in ("c=none", "c=rejected")
    if verdict == "UNKNOWN":
        return check == "c=none" and len(args) in (1, 3) and all(v.isascii() and v.isdigit() for v in args)
    if verdict.endswith("_UNVERIFIED"):
        if check not in _UNVERIFIED:
            return False
        verdict = verdict.removesuffix("_UNVERIFIED")
    elif check != _CERTIFIED.get(verdict):
        return False
    if verdict == "NH_GRAPH":
        return not args and check == "c=graph"
    if verdict == "NH_TC":
        if len(args) != 3 or args[0] not in ("L", "R"):
            return False
        args = args[1:]
    elif verdict not in ("HALT", "NH_CYCLER"):
        return False
    return len(args) == 2 and all(v.isascii() and v.isdigit() for v in args)


class DeepRun:
    def __init__(self, cases, out_dir, stages, *, jobs=None, mem_mib=2048, probe_seconds=10.0, accel_factor=4.0,
                 replay_cap=accel.DEFAULT_REPLAY_CAP, xcheck_seconds=600.0, span=4_000_000, method="auto",
                 log=None, trace_seconds=0.0, trace_mem_mib=384, trace_max_actions=90000):
        if method not in ("auto", "raw", "accel"):
            raise ValueError("method must be auto, raw or accel")
        self.cases, self.out, self.stages = cases, out_dir, [_step_count(s, "stage budget") for s in stages]
        if not self.stages or sorted(self.stages) != self.stages:
            raise ValueError("stage budgets must be positive and ascending")
        self.jobs = (os.cpu_count() or 2) if jobs is None else jobs
        if type(self.jobs) is not int or self.jobs < 1:
            raise ValueError("jobs must be a positive integer")
        self.mem_mib, self.probe_seconds, self.accel_factor = int(mem_mib), float(probe_seconds), float(accel_factor)
        self.replay_cap = _step_count(replay_cap, "replay cap", 0)
        self.xcheck_seconds, self.span, self.method = float(xcheck_seconds), int(span), method
        if not 16 <= self.mem_mib <= 2**31-1 or not 1 <= self.span < 2**31:
            raise ValueError("expected at least 16 MiB and a positive tape span, both under 2^31")
        if not (math.isfinite(self.probe_seconds) and self.probe_seconds >= 0.001 and
                math.isfinite(self.accel_factor) and self.accel_factor > 0 and
                math.isfinite(self.xcheck_seconds) and self.xcheck_seconds >= 0 and self.replay_cap >= 0):
            raise ValueError("invalid probe time, acceleration factor or replay budget")
        self.log = log or (lambda msg: sys.stderr.write(msg + "\n"))
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.trace = None
        if trace_seconds:
            from .deep_trace import TraceStage
            self.trace = TraceStage(self.out, trace_seconds, trace_mem_mib, trace_max_actions)
        self.status = {"started": time.time(), "nproc": self.jobs, "stage": None, "stages": {}, "inflight": {},
                       "done": False}
        self.failed = []                  # (idx, stage) of cases whose tool raised during this run
        os.makedirs(out_dir, exist_ok=True)
        self.results_path = os.path.join(out_dir, "results.tsv")
        self._trim_partial_line()
        self.read_results()             # validate the journal before building or launching tools
        self._running_results = None
        self.decide_exe = str(_cbuild.build("nh_decide.c", openmp=True)[0])
        self.raw_rate = None

    # ------------------------------------------------------------------ files
    def _trim_partial_line(self):
        """Recover a torn append with bounded reads, including a lost final newline."""
        if not os.path.exists(self.results_path):
            return
        with open(self.results_path, "rb+") as f:
            end = f.seek(0, os.SEEK_END)
            if not end:
                return
            # A completed run usually needs just this one byte.
            f.seek(-1, os.SEEK_END)
            if f.read(1) == b"\n":
                return
            # Inspect the trailer only at the true EOF. A torn probe that
            # ends after c=... still lacks next=..., so must be rerun.
            f.seek(max(0, end - 128))
            last = f.read(128).rstrip(b"\r").rsplit(b"\t", 2)
            if len(last) == 3 and (
                (last[-2].startswith(b"c=") and last[-1] in (b"next=raw", b"next=accel"))
                or (last[-2].startswith((b"m=raw", b"m=accel"))
                    and last[-1] in (b"c=replay", b"c=graph", b"c=none", b"c=rejected",
                                      b"c=xcheck:agree", b"c=xcheck:inconclusive"))
            ):
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
                self.log("restored missing newline after the results.tsv trailer")
            else:
                while end:
                    start = max(0, end - 65536)
                    f.seek(start)
                    cut = f.read(end - start).rfind(b"\n")
                    if cut >= 0 or start == 0:
                        f.truncate(start + cut + 1)
                        self.log("removed a partial final line from results.tsv")
                        break
                    end = start
            f.flush()
            os.fsync(f.fileno())

    def read_results(self):
        """Validate every receipt before indexing it, including earlier duplicate keys."""
        res = {}
        if not os.path.exists(self.results_path):
            return res
        want = {c[0]: (c[1], c[2]) for c in self.cases}
        with open(self.results_path, encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                p = line.rstrip("\n").split("\t")
                if not line.endswith("\n") or not _valid_receipt(p):
                    raise ValueError(f"{self.results_path}:{number}: malformed native receipt "
                                     "(verdict, fields or check disagree)")
                idx, budget = p[0], p[1]
                key = (idx, budget)
                pair = p[4], p[5]
                expected = want.setdefault(idx, pair)
                if pair != expected:
                    raise ValueError(f"{self.results_path}:{number}: the stored line of case {idx} (stage {budget}) "
                                     f"is for {p[4]} {p[5]}, but expected {expected[0]} {expected[1]}; "
                                     "this run directory belongs to another case list")
                if key in res and res[key] != p:
                    raise ValueError(f"{self.results_path}:{number}: conflicting duplicate for case {idx} "
                                     f"(stage {budget})")
                res[key] = p
        return res

    def append_result(self, idx, budget, wall, fields):
        # Keep multiline tool diagnostics inside their one TSV field.
        row = [idx, str(budget), f"{wall:.1f}"]
        row.extend(v.replace("\r", " ").replace("\n", " ").replace("\t", " ") for v in fields)
        if any(ch in idx for ch in "\t\r\n") or not _valid_receipt(row):
            raise ValueError(f"invalid native receipt for case {idx} (stage {budget})")
        with self.lock:
            with open(self.results_path, "a", encoding="utf-8") as f:
                f.write("\t".join(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if self._running_results is not None:
                self._running_results[(idx, row[1])] = row

    def write_status(self):
        try:
            with self.status_lock:
                with self.lock:
                    snap = json.dumps(dict(self.status, now=time.time()), indent=1)
                tmp = os.path.join(self.out, "status.json.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(snap)
                os.replace(tmp, os.path.join(self.out, "status.json"))
        except OSError:
            pass

    # ------------------------------------------------------------------ methods
    def run_raw(self, table, start, budget, span=None):
        """Literal decider on a bounded window.  -> (verdict, args)."""
        span = self.span if span is None else span
        cmd = [self.decide_exe, "-t", "1", "-T", str(budget), "-c", "-g", "", "-w", ""]
        if span < budget:
            cmd += ["-S", str(span)]
        p = subprocess.run(cmd, input=f"{table} {start}\n", capture_output=True, text=True)
        vline = next((ln for ln in p.stdout.splitlines() if ln.startswith("V\t")), None)
        if p.returncode != 0 or vline is None:
            return "ERROR", [f"rc={p.returncode}", (p.stderr or "").strip()[:120].replace("\t", " ")]
        f = vline.split("\t")
        return f[3], f[4:]

    def certify(self, table, start, verdict, args):
        """Literal replay of a raw-decider claim by the independent checker.  -> (verdict, args, check)."""
        if verdict in ("UNKNOWN", "ERROR"):
            return verdict, args, "none"
        if verdict not in ("HALT", "NH_CYCLER", "NH_TC", "NH_GRAPH"):
            return "ERROR", ["unexpected verdict", verdict] + args, "none"
        if verdict != "NH_GRAPH":
            last = int(args[0]) if verdict == "HALT" else int(args[-1])
            if last > self.replay_cap:
                return verdict + "_UNVERIFIED", args, "none"
        if accel.replay_check("\t".join(["V", table, start, verdict] + args)):
            return verdict, args, "graph" if verdict == "NH_GRAPH" else "replay"
        return "ERROR", ["checker rejected", verdict] + args, "rejected"

    def run_accel_stage(self, table, start, seconds):
        """Accelerated simulator for `seconds`.  -> (verdict, args, check, steps reached, stop reason)."""
        res = accel.run_accel(table, start, seconds=seconds, mem_mib=self.mem_mib)
        stop = res.get("stats", {}).get("stop", "")
        if res["verdict"] == "UNKNOWN":
            return "UNKNOWN", [str(res["steps"]), res.get("stats", {}).get("level", "0"), "0"], "none", res["steps"], stop
        try:
            out = accel.verify(table, start, res, replay_cap=self.replay_cap, xcheck_seconds=self.xcheck_seconds)
        except RuntimeError as exc:
            return "ERROR", [str(exc)[:200].replace("\t", " ")], "rejected", res.get("steps", 0), stop
        return out["verdict"], out["args"], out["check"], res.get("steps", 0), stop

    def measure_raw_rate(self):
        """Literal steps per second of one worker on this machine, from a known-answer control."""
        table, start, steps, ones = CONTROL
        best = 0.0
        for _ in range(3):
            t0 = time.time()
            verdict, args = self.run_raw(table, start, 10 ** 8, span=4_000_000)
            dt = max(time.time() - t0, 1e-3)
            if (verdict, args) != ("HALT", [str(steps), str(ones)]):
                raise RuntimeError(f"control failed: literal decider answered {verdict} {args}")
            best = max(best, steps / dt)
        res = accel.run_accel(table, start, mem_mib=64)
        if (res["verdict"], res.get("steps"), res.get("ones")) != ("HALT", steps, ones):
            raise RuntimeError(f"control failed: accelerated simulator answered {res.get('vline')}")
        if not accel.replay_check(res["vline"]):
            raise RuntimeError("control failed: the checker rejected a correct halting claim")
        return best

    # ------------------------------------------------------------------ one (case, stage)
    def do_probe(self, case):
        idx, table, start, _ = case
        t0 = time.time()
        # a short literal pass first: early halts, cyclers and translated cyclers are settled (and certified) here
        verdict, args = self.run_raw(table, start, min(self.stages[0], PROBE_RAW_STEPS))
        verdict, args, check = self.certify(table, start, verdict, args)
        if verdict != "UNKNOWN" or self.method == "raw":
            fields = ["V", table, start, verdict] + args + ["m=probe:raw", f"c={check}", "next=raw"]
        else:
            t1 = time.time()
            verdict, args, check, steps, stop = self.run_accel_stage(table, start, self.probe_seconds)
            rate = steps / max(time.time() - t1, 1e-3)
            pick = "accel" if (self.method == "accel" or rate >= self.accel_factor * self.raw_rate) else "raw"
            if stop in GIVE_UP and self.method != "accel":
                pick = "raw"
            fields = ["V", table, start, verdict] + args + ["m=probe:accel", f"c={check}", f"next={pick}"]
        self.append_result(idx, 0, time.time() - t0, fields)

    def do_stage(self, case, budget, method):
        idx, table, start, _ = case
        t0 = time.time()
        if method == "accel":
            seconds = max(self.probe_seconds, budget / self.raw_rate)
            verdict, args, check, _, stop = self.run_accel_stage(table, start, seconds)
            tag = "accel" if stop not in GIVE_UP else f"accel:{stop}"
        else:
            verdict, args = self.run_raw(table, start, budget)
            verdict, args, check = self.certify(table, start, verdict, args)
            tag = "raw"
        self.append_result(idx, budget, time.time() - t0, ["V", table, start, verdict] + args + [f"m={tag}", f"c={check}"])

    def _pool(self, label, todo, fn):
        with self.lock:
            self.status["stage"] = label
            self.status["stages"][str(label)] = {"cases": len(todo["all"]), "finished": len(todo["all"]) - len(todo["mine"]),
                                                 "began": time.time()}
        # Publish progress at stage transitions and on the 30 s ticker.
        # Each receipt is still synced individually by its writer.
        self.write_status()

        # Share one ordered iterator. Executor.map can otherwise queue a Future
        # for every case before the first slow simulation finishes.
        pending = iter(todo["mine"])

        def worker():
            while True:
                with self.lock:
                    case = next(pending, None)
                    if case is None:
                        return
                    key = f"{case[0]}@{label}"
                    self.status["inflight"][key] = time.time()
                try:
                    fn(case)
                except Exception as exc:  # retry only the failing case on restart
                    self.log(f"{time.strftime('%F %T')} case {case[0]} stage {label} failed: {exc!r}")
                    with self.lock:
                        self.failed.append((case[0], label))
                with self.lock:
                    self.status["inflight"].pop(key, None)
                    self.status["stages"][str(label)]["finished"] += 1

        with ThreadPoolExecutor(max_workers=self.jobs) as ex:
            try:
                futures = [ex.submit(worker) for _ in range(min(self.jobs, len(todo["mine"])))]
                for future in as_completed(futures):
                    future.result()
            finally:
                # On interruption, finish only the cases already in flight.
                with self.lock:
                    pending = iter(())
        with self.lock:
            self.status["stages"][str(label)]["ended"] = time.time()

    @staticmethod
    def _open(p):
        """True if a result row leaves the case open."""
        return p[6] == "UNKNOWN"

    def run(self):
        done_path = os.path.join(self.out, "DONE")
        if os.path.exists(done_path):
            os.remove(done_path)          # a run in progress is not done, whatever an earlier run left behind
        self.failed = []
        if self.trace:
            self.trace.load(self.cases)
        self.raw_rate = self.measure_raw_rate()
        self.log(f"controls OK; literal rate {self.raw_rate:.3g} steps/s per worker; {len(self.cases)} cases; "
                 f"stages {self.stages}; jobs {self.jobs}")
        stop_tick = threading.Event()

        def ticker():
            while not stop_tick.wait(30):
                self.write_status()

        threading.Thread(target=ticker, daemon=True).start()
        try:
            # The journal has one writer. Keep only this run's index, updated
            # under the append lock after fsync, instead of reparsing every stage.
            res = self._running_results = self.read_results()
            self._pool(0, dict(all=self.cases, mine=[c for c in self.cases if (c[0], "0") not in res]), self.do_probe)
            todo = [c for c in self.cases if (c[0], "0") in res and self._open(res[(c[0], "0")])]
            if self.trace:
                pending = self.trace.select(self.cases, res)
                self._pool('trace', dict(all=pending, mine=pending),
                           lambda case: self.trace.run_case(case, self.lock))
                blocked = {idx for idx, label in self.failed if label == 'trace'}
                todo = [c for c in todo if c[0] not in self.trace.checked and c[0] not in blocked]
            method = {}
            for c in todo:
                tag = res[(c[0], "0")][-1]
                method[c[0]] = "accel" if tag == "next=accel" else "raw"
            for budget in self.stages:
                mine = [c for c in todo if (c[0], str(budget)) not in res]
                self._pool(budget, dict(all=todo, mine=mine), lambda c, b=budget: self.do_stage(c, b, method[c[0]]))
                nxt = []
                for c in todo:
                    p = res.get((c[0], str(budget)))
                    if p is None or not self._open(p):
                        continue
                    if method[c[0]] == "raw" and p[7].isdigit() and int(p[7]) < budget:
                        method[c[0]] = "accel"      # left the tape window: only the accelerated method can go on
                    elif p[-2].startswith("m=accel:"):
                        method[c[0]] = "raw"        # the accelerated method gave up (see GIVE_UP): literal from here
                    nxt.append(c)
                todo = nxt
        finally:
            self._running_results = None
            stop_tick.set()
        with self.lock:
            self.status["done"] = not self.failed
            self.status["failed"] = [f"{idx}@{label}" for idx, label in self.failed]
            self.status["stage"] = None
        self.write_status()
        if self.failed:
            self.log(f"{len(self.failed)} case run(s) failed; DONE is not "
                     f"written. Run the same command again to retry them.")
        else:
            with open(done_path, "w", encoding="utf-8") as f:
                f.write(f"{int(time.time())}\n")
        return self._summary(res)

    def summary(self):
        return self._summary(self.read_results())

    def _summary(self, results):
        mine = {c[0] for c in self.cases}
        final = {}
        for (idx, budget), p in results.items():
            if idx in mine and (idx not in final or int(budget) > int(final[idx][1])):
                final[idx] = p
        promoted = {}
        if self.trace:
            promoted = {idx: record for idx, record in self.trace.checked.items()
                        if final[idx][6] in ('UNKNOWN', 'HALT_UNVERIFIED')}
            final.update(promoted)
        counts = {}
        for p in final.values():
            counts[p[6]] = counts.get(p[6], 0) + 1
        result = dict(cases=len(self.cases), final_verdicts=dict(sorted(counts.items())),
                    certified=sum(1 for p in final.values()
                                  if p[-2 if p[1] == "0" else -1] == _CERTIFIED.get(p[6])),
                    unverified=sum(1 for p in final.values() if p[6].endswith("_UNVERIFIED")),
                    errors=sum(1 for p in final.values() if p[6] == "ERROR"),
                    no_result=len(mine) - len(final), failed_runs=len(self.failed),
                    raw_rate=round(self.raw_rate or 0))
        if self.trace:
            result['trace_certified'] = len(promoted)
            result['certified'] += len(promoted)
        return result


#: known answers for ``selftest``: (table, start, verdict, args)
SELFTEST = (
    (CONTROL[0], "A", "HALT", ["47176870", "4098"]),
    ("1RB1LB_1LA1RZ", "A", "HALT", ["6", "4"]),
    ("0RB1RZ_0LA1RZ", "A", "NH_CYCLER", ["2", "4"]),
    ("0RA1RZ", "A", "NH_TC", ["R", "1", "2"]),
    ("1RB0LB_1LA0RA", "A", "NH_GRAPH", []),
)


def selftest():
    """Known-answer controls for the compiled tools. Returns a dict whose "selftest" entry
    is "OK" or "FAILED" (with the failing checks listed)."""
    from . import _csim, decide
    from .machine import parse_table
    t0, failed = time.time(), []

    def check(name, got, want):
        if got != want:
            failed.append(dict(check=name, got=repr(got)[:200], want=repr(want)[:200]))

    for checker in ("c", "py"):
        pairs = [(t, s) for t, s, _, _ in SELFTEST]
        res = decide.decide_pairs(pairs, effort="deep", checker=checker)
        want = SELFTEST
        check(f"decide/{checker}", [(r["verdict"], list(r["args"])) for r in res], [(v, a) for _, _, v, a in want])
        check(f"decide/{checker}/rejected", sum(len(r["rejected"]) for r in res), 0)
    table, start, steps, ones = CONTROL
    res = accel.run_accel(table, start, mem_mib=64)
    check("accel", (res["verdict"], res.get("steps"), res.get("ones")), ("HALT", steps, ones))
    out = accel.verify(table, start, res)
    check("accel/replay", (out["verdict"], out["check"]), ("HALT", "replay"))
    other = accel.PyAccel(table, start).run()
    check("accel/python", (other["verdict"], other.get("steps"), other.get("ones")), ("HALT", steps, ones))
    for wrong in (f"V\t{table}\t{start}\tHALT\t{steps + 1}\t{ones}", f"V\t{table}\t{start}\tHALT\t{steps}\t{ones + 1}",
                  f"V\t{table}\t{start}\tNH_CYCLER\t8\t14", f"V\t{table}\t{start}\tNH_GRAPH"):
        check("checker rejects " + " ".join(wrong.split("\t")[3:]), accel.replay_check(wrong), False)
        check("python checker rejects " + " ".join(wrong.split("\t")[3:4]), accel.replay_check(wrong, checker="py"), False)
    sim = _csim.FastSim(parse_table(table))
    sim.run(10 ** 8)
    st = sim.stats()
    check("run --fast", (st["status"], st["steps"], st["ones"]), ("HALT", steps, ones))
    return dict(selftest="FAILED" if failed else "OK", failed=failed, compiler=_cbuild.compiler(),
                cpus=os.cpu_count(), seconds=round(time.time() - t0, 1))


def add_subparser(modes):
    modes.add_parser("selftest", help="known-answer controls for the compiled tools (deciders, checkers, simulators)")
    p = modes.add_parser("deep", help="staged deep runs of open cases; literal or accelerated simulation per case")
    p.add_argument("cases", help="file of 'idx <TAB> table <TAB> start [<TAB> family]' or 'TABLE START' lines")
    p.add_argument("--out", required=True, help="run directory (results.tsv, status.json, DONE)")
    p.add_argument("--priority-jsonl", metavar="FILE",
                   help="submit matching cases first by search scan or rank signal, keeping all cases")
    p.add_argument("--stages", nargs="+", default=["1e10", "1e11", "1e12"],
                   help="ascending integer budgets in literal steps, 1..2^63-1 (default 1e10 1e11 1e12)")
    p.add_argument("--jobs", type=int, default=None, help="cases run at once (default: CPUs)")
    p.add_argument("--mem-mib", type=int, default=2048, help="memory per accelerated run (default 2048)")
    p.add_argument("--probe-seconds", type=float, default=10.0)
    p.add_argument("--accel-factor", type=float, default=4.0,
                   help="use the accelerated method when its probe is this many times faster than literal (default 4)")
    p.add_argument("--method", choices=("auto", "raw", "accel"), default="auto")
    p.add_argument("--replay-cap", default=accel.DEFAULT_REPLAY_CAP,
                   help="independent literal replay limit in steps, 0..2^63-1")
    p.add_argument("--xcheck-seconds", type=float, default=600.0,
                   help="time for the second accelerated implementation on claims beyond the replay cap (0 = skip)")
    p.add_argument("--check-traces", action="store_true",
                   help="only replay all recorded trace proofs, without simulation, search or ledger updates")
    p.add_argument("--trace-seconds", type=float, default=0.0,
                   help="extra per-case wall budget for one block trace attempt after probe (0 disables)")
    p.add_argument("--trace-mem-mib", type=int, default=384,
                   help="trace worker address-space ceiling where supported (default 384 MiB)")
    p.add_argument("--trace-max-actions", type=int, default=90000,
                   help="plain block action limit per initial width (default 90000)")
    p.add_argument("--span", type=int, default=4_000_000, help="tape window (+- cells) of the literal method")


def run_cli(args, emit):
    if args.mode == "selftest":
        res = selftest()
        emit(res)
        if res["selftest"] != "OK":
            raise SystemExit(1)
        return
    cases = read_cases(args.cases)
    if args.check_traces:
        from .deep_trace import TraceStage
        stage = TraceStage(args.out, args.trace_seconds or 10.0, args.trace_mem_mib, args.trace_max_actions)
        audit = stage.audit(cases)
        emit(audit)
        if not audit['trace_certified']:
            raise SystemExit(3)
        return
    if args.priority_jsonl is not None:
        cases = prioritize_cases(cases, args.priority_jsonl)
    run = DeepRun(cases, args.out, args.stages, jobs=args.jobs, mem_mib=args.mem_mib,
                  probe_seconds=args.probe_seconds, accel_factor=args.accel_factor, replay_cap=args.replay_cap,
                  xcheck_seconds=args.xcheck_seconds, span=args.span, method=args.method,
                  trace_seconds=args.trace_seconds, trace_mem_mib=args.trace_mem_mib,
                  trace_max_actions=args.trace_max_actions)
    summary = run.run()
    emit(summary)
    if summary["failed_runs"] or summary["no_result"]:
        raise SystemExit(1)               # some case has no result: the run is not complete
