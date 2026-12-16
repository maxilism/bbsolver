"""Run-length and symbolic execution of digit-alphabet machines, with finite literal replay.

  plain_run   step-by-step simulation on a dict tape (reference semantics)
  RSim        exact simulation on a run-length tape with big-integer run lengths; the only acceleration is the
              "sweep": if delta(q, s) = (s, dir, q) the head crosses the whole run of s cells at once
  sym_run     symbolic execution on a finite window that may contain blocks d^N with N >= 0 unknown; a block may
              only be crossed by a sweep (valid for every N by induction on N), everything else must happen on
              literal cells.  Used to derive micro-rules for all parameter values.
  replay_rule independent check of a sym_run result: every block is given each length 0..max_n and the window is
              run literally with the solver's own table parser; exit side, state and final window must agree.

    bbsolver sym-run TABLE "0 1^N [B] 1 1^M 0"

What a result is worth: sym_run's rule is an argument by induction made by this code.  ``replayed`` in the
command's output says how many concrete instances the literal replay confirmed; that is a finite check.  A rule
used in a proof should be stated with both.

Tables use Machine notation. This module stops at the *read* of either Z or ---,
before any final write/move. Both observations are called HALT here.
"""
import itertools
import re

from .api import Machine
from .labels import HALT, state_index, state_label


def parse_tm(text):
    """Build the labelled transition map from a Machine, table text or JSON rows."""
    machine = text if isinstance(text, Machine) else Machine(text)
    return {
        (state_label(q), s): None if tr is None or tr[2] == HALT else (tr[0], tr[1], state_label(tr[2]))
        for q, row in enumerate(machine.table)
        for s, tr in enumerate(row)
    }


# ---------------------------------------------------------------- configurations as text
_CONCRETE = re.compile(r"([0-9])(?:\^([0-9]+))?")
_SYMBOLIC = re.compile(r"([0-9])(?:\^([A-Za-z_][A-Za-z0-9_]*))?")


def _parse_window(text, pattern, tm):
    """Read one marker and (digit, optional exponent) pairs, before expansion."""
    if not isinstance(text, str):
        raise ValueError("expected a window string")
    cells, state, head = [], None, None
    for token in text.split():
        if token.startswith("["):
            if state is not None:
                raise ValueError("expected exactly one head marker")
            # [A] wraps a letter, but [51] is already the complete live label.
            state = token[1] if re.fullmatch(r"\[[A-Za-z]\]", token) else token
            state_index(state)
            head = len(cells)
            continue
        m = pattern.fullmatch(token)
        if not m:
            raise ValueError(f"invalid window token {token!r}")
        cells.append((int(m[1]), m[2]))
    if state is None or head == len(cells):
        raise ValueError("expected one head marker before a cell")
    if tm is not None:
        if (state, 0) not in tm:
            raise ValueError(f"state {state!r} outside the table")
        for sym, _ in cells:
            if (state, sym) not in tm:
                raise ValueError(f"symbol {sym} outside the table alphabet")
    return state, head, cells


def parse_cfg(text, tm=None):
    """returns (state, cells_left(list of [sym,count], far..near), cur_sym, cells_right(near..far))"""
    state, head, cells = _parse_window(text, _CONCRETE, tm)
    left, right, cur = [], [], None
    for i, (sym, count) in enumerate(cells):
        cnt = int(count or 1)
        if cnt == 0:
            continue
        if i < head:
            left.append([sym, cnt])
        elif cur is None:
            cur = sym
            cnt -= 1
            if cnt:
                right.append([sym, cnt])
        else:
            right.append([sym, cnt])
    if cur is None:
        raise ValueError("expected a nonempty run after the head marker")
    return state, left, cur, right


# ---------------------------------------------------------------- plain simulator
def plain_run(tm, cfg_text, stop, max_steps):
    """stop(state, tape_dict, pos) -> bool, tested after every step.  returns (kind, steps, state, tape, pos)"""
    state, left, cur, right = parse_cfg(cfg_text, tm)
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    tape, p = {}, 0
    for sym, cnt in left:
        for _ in range(cnt):
            tape[p] = sym
            p += 1
    pos = p
    tape[p] = cur
    p += 1
    for sym, cnt in right:
        for _ in range(cnt):
            tape[p] = sym
            p += 1
    for step in range(1, max_steps + 1):
        tr = tm[(state, tape.get(pos, 0))]
        if tr is None:
            return "HALT", step, state, tape, pos
        tape[pos] = tr[0]
        pos += tr[1]
        state = tr[2]
        if stop(state, tape, pos):
            return "STOP", step, state, tape, pos
    return "LIMIT", max_steps, state, tape, pos


def tape_runs(tape, pos):
    """Run lengths strictly left of pos, starting at the first nonblank cell."""
    nonblank = [k for k, v in tape.items() if v != 0 and k < pos]
    if not nonblank:
        return []
    out = []
    for k in range(min(nonblank), pos):
        v = tape.get(k, 0)
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


# ---------------------------------------------------------------- run-length simulator
class RSim:
    def __init__(self, tm, cfg_text):
        self.tm = tm
        self.q, left, self.cur, right = parse_cfg(cfg_text, tm)
        self.L, self.R = [], []          # stacks, nearest run last; no zero run at the bottom
        for sym, cnt in left:
            self._push(self.L, sym, cnt)
        for sym, cnt in reversed(right):
            self._push(self.R, sym, cnt)
        self.steps = 0
        self.halted = False

    @staticmethod
    def _push(st, sym, cnt):
        if cnt == 0:
            return
        if st and st[-1][0] == sym:
            st[-1][1] += cnt
        elif st or sym != 0:
            st.append([sym, cnt])

    @staticmethod
    def _pop1(st):
        if not st:
            return 0
        sym = st[-1][0]
        st[-1][1] -= 1
        if st[-1][1] == 0:
            st.pop()
        return sym

    def step(self):
        """one macro step; returns False when halted, None if the head runs away over blank tape forever"""
        if self.halted:
            return False
        tr = self.tm[(self.q, self.cur)]
        if tr is None:
            self.halted = True
            self.steps += 1
            return False
        w, d, nq = tr
        side, other = (self.R, self.L) if d > 0 else (self.L, self.R)
        if w == self.cur and nq == self.q:
            n = 0
            if side and side[-1][0] == self.cur:
                n = side.pop()[1]
            elif not side and self.cur == 0:
                return None
            self._push(other, self.cur, n + 1)
            self.steps += n + 1
        else:
            self._push(other, w, 1)
            self.steps += 1
        self.cur = self._pop1(side)
        self.q = nq
        return True

    def left_runs(self):
        return [list(r) for r in self.L]


def kform(left_runs):
    """left_runs far..near, tape just left of the head.  Returns (entries c_1.. as list nearest first, b) for
    0^inf 1^(c_m) 0 ... 0 1^(c_1) 0 1^b [head], or None if the last run is not a block of ones."""
    if not left_runs:
        return [], 0
    runs = [list(r) for r in left_runs]
    if any(sym not in (0, 1) for sym, _ in runs):
        raise ValueError("kform requires binary runs")
    if runs[-1][0] != 1:
        return None
    b = runs.pop()[1]
    entries = []
    while runs:
        z = runs.pop()
        if z[0] != 0:
            raise ValueError("kform: expected a zero run")
        entries.extend([0] * (z[1] - 1))
        if runs:
            entries.append(runs.pop()[1])
        else:
            return None                      # cannot happen: no zero run at the bottom
    return entries, b


def kcfg(entries, b, state="A"):
    """text of K(c_m..c_1; b): entries listed nearest first (c_1 first)."""
    parts = []
    for c in reversed(entries):
        if c:
            parts.append("1^%d" % c)
        parts.append("0")
    while parts and parts[0] == "0":
        parts.pop(0)
    if b:
        parts.append("1^%d" % b)
    state_index(state)
    marker = state if state.startswith("[") else f"[{state}]"
    return " ".join(parts + [marker, "0"])


# ---------------------------------------------------------------- symbolic window execution
def _step_limit(max_steps):
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")


def sym_run(tm, lhs, max_steps=10000):
    """Execute a finite window of digit literals and d^NAME blocks, with one [STATE] marker.

    Return (kind, state, normalised window, halt_cell). The last field is the
    input token offset excluding the marker, or None on an L/R exit.
    """
    _step_limit(max_steps)
    q, pos, cells = _parse_window(lhs, _SYMBOLIC, tm)
    if cells[pos][1] is not None:
        raise ValueError("the head must start on a literal cell")
    win = [sym if name is None else (sym, name) for sym, name in cells]
    for _ in range(max_steps):
        tr = tm[(q, win[pos])]
        if tr is None:
            return "HALT", q, norm(win), pos
        w, d, q = tr
        win[pos] = w
        pos += d
        while 0 <= pos < len(win) and isinstance(win[pos], tuple):
            sym, _name = win[pos]
            if tm[(q, sym)] != (sym, d, q):
                raise ValueError(f"state {q} cannot sweep symbol {sym} in direction {d}")
            pos += d
        if pos < 0 or pos >= len(win):
            return "L" if pos < 0 else "R", q, norm(win), None
    raise ValueError("symbolic step limit reached")


def norm(win):
    """Combine adjacent runs of the same digit. Keep standalone literal zeros as 0."""
    out = []
    for sym, group in itertools.groupby(win, lambda c: c[0] if isinstance(c, tuple) else c):
        count, names = 0, []
        for c in group:
            if isinstance(c, tuple):
                names.append(c[1])
            else:
                count += 1
        if sym == 0 and not names:
            out.extend([0] * count)
        else:
            out.append((str(sym), count, tuple(sorted(names))))
    return out


def show(win):
    s = []
    for c in win:
        if c == 0:
            s.append("0")
        else:
            e = "+".join(list(c[2]) + ([str(c[1])] if c[1] or not c[2] else []))
            s.append(f"{c[0]}^({e})")
    return " ".join(s)


# ---------------------------------------------------------------- literal replay of a symbolic rule
def _assignments(names, max_n):
    """Lexicographic product without materializing the range up to max_n."""
    values = dict.fromkeys(names, 0)
    while True:
        yield values.copy()
        for name in reversed(names):
            if values[name] < max_n:
                values[name] += 1
                break
            values[name] = 0
        else:
            return


def _replay(machine, lhs, rule, max_n, max_steps):
    _step_limit(max_steps)
    if type(max_n) is not int or max_n < 0:
        raise ValueError("max_n must be a nonnegative integer")
    kind, state, win, hp = rule
    start, head, cells = _parse_window(lhs, _SYMBOLIC, None)
    names = sorted({name for _, name in cells if name is not None})
    count = 0
    for val in _assignments(names, max_n):
        tape, pos, q = [], None, state_index(start)
        # A symbolic halt offset counts one token per variable block. Translate
        # it to a concrete tape index before comparing the literal observation.
        halt_pos = None
        for i, (sym, name) in enumerate(cells):
            if i == head:
                pos = len(tape)
            if type(hp) is int and i == hp and name is None:
                halt_pos = len(tape)
            tape.extend([sym] * (1 if name is None else val[name]))
        got = None
        for _ in range(max_steps):
            tr = machine.table[q][tape[pos]]
            if tr is None or tr[2] == HALT:
                got = ("HALT", state_label(q), pos)
                break
            tape[pos], pos, q = tr[0], pos + tr[1], tr[2]
            if pos < 0 or pos >= len(tape):
                got = ("L" if pos < 0 else "R", state_label(q), None)
                break
        want_tape = []
        for c in win:
            if c == 0:
                want_tape.append(0)
            else:
                sym, const, blocks = c
                want_tape.extend([int(sym)] * (const + sum(val[n] for n in blocks)))
        count += 1
        if (got != (kind, state, halt_pos) or (kind != "HALT" and hp is not None)
                or tape != want_tape):
            return False, count, dict(values=val, got=got, tape="".join(map(str, tape)))
    return True, count, None


def replay_rule(table, lhs, max_n=6, max_steps=1_000_000):
    """Check the symbolic rule on every assignment in 0..max_n with literal Machine rows.

    Returns (ok, instances, first_mismatch). A mismatch with got=None means
    that literal replay exhausted max_steps before it could decide the test.
    """
    machine = table if isinstance(table, Machine) else Machine(table)
    rule = sym_run(parse_tm(machine), lhs)
    return _replay(machine, lhs, rule, max_n, max_steps)


def add_subparser(modes):
    p = modes.add_parser("sym-run", help="symbolic window execution with digit blocks and finite replay")
    p.add_argument("table", help="compact notation or JSON rows, 2–10 symbols")
    p.add_argument("lhs", help="digits and d^NAME blocks with [A], [a] or [51] before a literal head cell")
    p.add_argument("--max-n", type=int, default=6, help="replay every block length 0..MAX_N (default 6)")
    p.add_argument("--max-steps", type=int, default=10000, help="symbolic step limit (default 10000)")


def run_cli(args, emit):
    machine = Machine(args.table)
    rule = sym_run(parse_tm(machine), args.lhs, args.max_steps)
    kind, state, win, hp = rule
    ok, n, bad = _replay(machine, args.lhs, rule, args.max_n, 1_000_000)
    if ok:
        evidence = ("symbolic rule for all block lengths (induction made by this code); literally replayed for "
                    "%d instances with block lengths 0..%d" % (n, args.max_n))
    elif bad["got"] is None:
        evidence = f"INCOMPLETE: literal replay number {n} reached the step limit"
    else:
        evidence = ("REFUTED: literal replay number %d contradicts this rule (see mismatch); the rule is wrong and "
                    "must not be used" % n)
    emit(dict(table=args.table, lhs=args.lhs, exit=kind, state=state, window=show(win), halt_cell=hp,
              replayed=n, replay_ok=ok, mismatch=bad, evidence=evidence))
    if not ok:
        raise SystemExit(1)
