"""Compact Busy Beaver notation, literal tape simulation and window replay."""

from dataclasses import is_dataclass, replace
from functools import lru_cache
import json
from operator import index

from .labels import ALPHABET, HALT, INSTRUCTION, dest_label, state_index, state_label


def state_residues(groups, states):
    """Validate a labelled partition such as ['AC', 'BD']; return state -> residue."""
    if not isinstance(groups, (tuple, list)) or len(groups) < 2:
        raise ValueError('expected two or more residue classes')
    phases = {}
    for p, group in enumerate(groups):
        for q in group:
            if isinstance(q, str):
                q = state_index(q)
            if type(q) is not int or not 0 <= q < states or q in phases:
                raise ValueError('invalid or repeated partition member')
            phases[q] = p
    if len(phases) != states:
        raise ValueError('partition must cover all states')
    return phases


def _decode_instruction(token):
    write, move, dest = token[0], token[1], token[2:]
    target = HALT if dest == "Z" else state_index(dest)
    return (int(write), 1 if move == "R" else -1, target)


_short_instruction = lru_cache(maxsize=2048)(_decode_instruction)


def _matched_transition(token, states, symbols):
    """Decode an INSTRUCTION match, checking dimensions even on cache hits."""
    # Cache up to three-digit labels, avoiding arbitrary-length destinations.
    if type(token) is str and len(token) <= 7:
        tr = _short_instruction(token)
    else:
        tr = _decode_instruction(token)
    if tr[0] >= symbols or tr[2] >= states:
        raise ValueError(f"instruction outside table dimensions: {token}")
    return tr


def parse_transition(token, states, symbols):
    """Parse one write/move/destination token or '---'."""
    if token == "---":
        return None
    if not INSTRUCTION.fullmatch(token):
        raise ValueError(f"invalid instruction {token!r}")
    return _matched_transition(token, states, symbols)


def _parse_rows(rows):
    """JSON rows: null or [write, L|R, zero-based destination | Z]."""
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], list):
        raise ValueError('expected nonempty JSON table rows')
    symbols = len(rows[0])
    if not 2 <= symbols <= 10:
        raise ValueError('expected 2–10 symbols')
    table = []
    for row in rows:
        if not isinstance(row, list) or len(row) != symbols:
            raise ValueError('ragged JSON transition rows')
        parsed = []
        for tr in row:
            if tr is None:
                parsed.append(None)
                continue
            if not isinstance(tr, list) or len(tr) != 3:
                raise ValueError('expected [write, move, destination] or null')
            w,d,n = tr
            if (type(w) is not int or not 0 <= w < symbols or d not in ('L','R')
                    or (n != 'Z' and (type(n) is not int or not 0 <= n < len(rows)))):
                raise ValueError(f'invalid JSON transition: {tr!r}')
            parsed.append((w, 1 if d == 'R' else -1, HALT if n == 'Z' else n))
        table.append(parsed)
    return table


def _decode_row(row, states, symbols):
    tokens = INSTRUCTION.findall(row)
    width = len(tokens)
    if ''.join(tokens) != row or not 2 <= width <= 10:
        raise ValueError('each row must consist of 2–10 valid transition tokens')
    if symbols is not None and width != symbols:
        raise ValueError('all rows must have the same number of symbols')
    return tuple([None if t == '---' else _matched_transition(t, states, width)
                  for t in tokens])


# Only immutable data is shared, with both dimensions in the key.
_ROW_CACHE_SIZE = 2048
_compact_row = lru_cache(maxsize=_ROW_CACHE_SIZE)(_decode_row)


def parse_table(code):
    """Parse compact text or JSON, returning independently mutable lists."""
    return _parse_table(code, immutable=False)


def _parse_table(code, *, immutable):
    if isinstance(code, list):
        table = _parse_rows(code)
    elif not isinstance(code, str):
        raise ValueError('expected table text or JSON rows')
    elif code.lstrip().startswith('['):
        table = _parse_rows(json.loads(code))
    else:
        rows = code.split("_")
        states = len(rows)
        symbols = None
        table = []
        # Avoid displacing the entire cache with a single large table.
        cache_rows = type(code) is str and states <= _ROW_CACHE_SIZE
        decode_row = _compact_row if cache_rows else _decode_row
        for row in rows:
            parsed = decode_row(row, states, symbols)
            symbols = len(parsed)
            table.append(parsed if immutable else list(parsed))
        return tuple(table) if immutable else table
    return tuple(map(tuple, table)) if immutable else table


def _validate_table(table):
    """Check a parsed table before simulation, transformation or formatting."""
    if not isinstance(table, (list, tuple)) or not table or not isinstance(table[0], (list, tuple)):
        raise ValueError("expected nonempty transition table")
    symbols = len(table[0])
    if not 2 <= symbols <= 10:
        raise ValueError("expected 2 to 10 symbols")
    for row in table:
        if not isinstance(row, (list, tuple)) or len(row) != symbols:
            raise ValueError("ragged transition table")
        for tr in row:
            if tr is None:
                continue
            if not isinstance(tr, (list, tuple)) or len(tr) != 3:
                raise ValueError("expected a transition triple or None")
            write, move, dest = tr
            if (type(write) is not int or not 0 <= write < symbols
                    or type(move) is not int or move not in (-1, 1)
                    or type(dest) is not int or not HALT <= dest < len(table)):
                raise ValueError(f"invalid transition {tr!r}")


def _compact_token(tr):
    if tr is None:
        return "---"
    write, direction, dest = tr
    state = dest_label(dest)
    return f"{write}{'R' if direction == 1 else 'L'}{state}"


def format_table(table, *, compact=None):
    """Canonical text: compact through Q=51; lossless JSON rows thereafter.

    Pass ``compact=True`` to emit ``_``-delimited ``[q]`` text for any ``Q``,
    or ``compact=False`` to emit lossless JSON rows.
    """
    _validate_table(table)
    return _format_table(table, compact=compact)


def _format_table(table, *, compact=None):
    use_json = (len(table) > len(ALPHABET)) if compact is None else (not compact)
    if use_json:
        rows = [[None if tr is None else [tr[0], 'R' if tr[1] == 1 else 'L',
                 'Z' if tr[2] == HALT else tr[2]] for tr in row] for row in table]
        return json.dumps(rows, separators=(',', ':'))
    return "_".join("".join(map(_compact_token, row)) for row in table)


def _arguments(table, steps, word, head, start):
    _validate_table(table)
    if any(isinstance(x, bool) for x in (steps, head, start)):
        raise ValueError("expected integer steps, head and start")
    if not isinstance(word, str):
        if iter(word) is not word:
            raise TypeError("expected a tape string or iterator")
        word = "".join(word)
    return index(steps), word, index(head), index(start)


def simulate_traced(table, steps, word="", head=0, start=0):
    """Run a literal simulation and return execution stats plus visited slots."""
    return _simulate_python(table, *_arguments(table, steps, word, head, start), trace=True)


def _simulate_python(table, steps, word, head, start, *, trace):
    """Share the transition loop, collecting optional diagnostics only on request."""
    steps, head, start = index(steps), index(head), index(start)
    if steps < 0 or not 0 <= start < len(table):
        raise ValueError("invalid step limit or start state")
    alphabet = "0123456789"[:len(table[0])]
    if not isinstance(word, str):
        word = "".join(word)
    if word.strip(alphabet):
        raise ValueError("initial tape contains a symbol outside the alphabet")
    tape = {i: int(c) for i, c in enumerate(word) if c != "0"}
    state = start
    count = 0
    min_h = head
    max_h = head
    visited = set() if trace else None
    undefined_slot = None
    probed_defined = None
    while state != HALT:
        sym = tape.get(head, 0)
        instruction = table[state][sym]
        # The first missing read wins even if it lands exactly at the budget.
        if instruction is None:
            status = "UNDEFINED"
            if visited is not None:
                undefined_slot = (state, sym)
                visited.add(undefined_slot)
            break
        if count == steps:
            status = "STEP_LIMIT"
            if visited is not None:
                probed_defined = (state, sym)
            break
        if visited is not None:
            visited.add((state, sym))
        write, direction, state = instruction
        if write:
            tape[head] = write
        elif sym:
            del tape[head]
        head += direction
        count += 1
        if visited is not None and state != HALT:
            if head < min_h:
                min_h = head
            elif head > max_h:
                max_h = head
    else:
        status = "HALT"
    ones = sum(v == 1 for v in tape.values())
    # Even one write can leave a vast blank gap between two occupied cells.
    if visited is None:
        return dict(status=status, steps=count, head=head, state=dest_label(state),
                    ones=ones, nonblank=len(tape))
    if tape:
        lo, hi = min(tape), max(tape)
        tape_word = "".join(str(tape.get(i, 0)) for i in range(lo, hi + 1))
    else:
        tape_word = ""
    return dict(status=status, steps=count, head=head,
                state=dest_label(state),
                state_index=state,
                ones=ones, nonblank=len(tape),
                min_head=min_h, max_head=max_h, visited=visited,
                undefined_slot=undefined_slot, probed_defined=probed_defined,
                tape_word=tape_word)


#: with ``fast=None`` the compiled simulator is used from this many steps on (when it can be built)
FAST_AUTO_STEPS = 100_000


def simulate(table, steps, word="", head=0, start=0, fast=False):
    """Literal simulation.  ``fast=False`` (default): the Python reference interpreter.  ``fast=True``: the
    compiled simulator (``_csim``), raising if it cannot be built.  ``fast=None``: compiled for long runs
    when available, otherwise Python.  Both give identical results."""
    return _simulate_with_backend(table, *_arguments(table, steps, word, head, start), fast)[0]


def _simulate_with_backend(table, steps, word, head, start, fast):
    if fast is None:
        steps = index(steps)
    if fast or (fast is None and steps >= FAST_AUTO_STEPS):
        # A failed native attempt must not consume an iterator before fallback.
        if not isinstance(word, str):
            word = "".join(word)
        from . import _cbuild, _csim
        try:
            return _csim.simulate_fast(table, steps, word, head, start), "c"
        except (_cbuild.BuildError, OSError, ValueError):
            if fast:
                raise
    return _simulate_python(table, steps, word, head, start, trace=False), "python"


def replay_sweep(table, sweep, state):
    """Replay a strict one-pass single- or multi-cell sweep from state."""
    length = len(sweep.read)
    step_dir = 1 if sweep.move == "R" else -1
    indices = range(length) if step_dir == 1 else range(length - 1, -1, -1)
    cur = state
    for idx in indices:
        instruction = table[cur][int(sweep.read[idx])]
        if instruction is None:
            return False
        write, direction, nxt = instruction
        if nxt == HALT or write != int(sweep.write[idx]) or direction != step_dir:
            return False
        cur = nxt
    return cur == state


def _first_visit_bound(limit, table, lo, hi):
    # After all confined configurations have been seen, a deterministic
    # film cannot encounter a new endpoint. Avoid huge powers for wide tapes.
    size=hi-lo+1
    return limit if size>=limit.bit_length() else min(limit,len(table)*size*len(table[0])**size)


def replay_window_steps(table, rule, state, exit_symbol, *, end_state=None):
    """Replay a bounded window; return (outcome_or_None, dest_or_None, visited_slots, steps)."""
    tape = list(map(int, rule.tape))
    head = rule.head
    min_h = 0 if rule.min_head is None else rule.min_head
    max_h = len(tape) - 1 if rule.max_head is None else rule.max_head
    visited = set()
    if rule.out == 'internal' and end_state is None:
        raise ValueError('internal replay needs the concrete end state')
    limit=_first_visit_bound(rule.within,table,min_h,max_h) if rule.out=='internal' else rule.within
    steps = 0
    for step_idx in range(limit):
        if not min_h <= head <= max_h:
            return None, None, visited, step_idx
        symbol = tape[head]
        visited.add((state, symbol))
        instruction = table[state][symbol]
        if instruction is None:
            if exit_symbol is None or symbol != exit_symbol:
                return None, None, visited, step_idx
            outcome = "exit"
            steps = step_idx
            break
        write, direction, state = instruction
        tape[head] = write
        steps = step_idx + 1
        if state == HALT:
            outcome = "halt"
            break
        head += direction
        if rule.out == 'internal' and state == end_state:
            if head != rule.end_head or not min_h <= head <= max_h:
                return None, None, visited, steps
            outcome = 'internal'
            break
        if head < 0 or head >= len(tape):
            outcome = "left" if head < 0 else "right"
            break
    else:
        return None, None, visited, limit
    allowed = (rule.out,) if isinstance(rule.out, str) else rule.out
    if outcome not in allowed:
        return None, None, visited, steps
    if rule.writes is not None and any(c != "?" and int(c) != v for c, v in zip(rule.writes, tape)):
        return None, None, visited, steps
    return outcome, state, visited, steps


def replay_window_outcome(table, rule, state, exit_symbol, *, end_state=None):
    """Replay a bounded window; return (outcome_or_None, dest_or_None, visited_slots)."""
    outcome, dest, visited, _ = replay_window_steps(
        table, rule, state, exit_symbol, end_state=end_state
    )
    return outcome, dest, visited


def first_entry_matches(table, rule, state, targets):
    """All admissible end ports for one start, in ONE literal pass. A bad
    first arrival rules that state out, not every possible endpoint."""
    pending=set(targets); accepted=[]; h=rule.head; tape=list(rule.tape)
    lo=rule.min_head or 0; hi=len(tape)-1 if rule.max_head is None else rule.max_head
    for _ in range(_first_visit_bound(rule.within,table,lo,hi)):
        if not pending: break
        tr=table[state][int(tape[h])]
        if tr is None: break
        w,d,state=tr; tape[h]=str(w); h+=d
        if state==HALT or not lo<=h<=hi: break
        if state in pending:
            pending.remove(state)
            if h==rule.end_head and (rule.writes is None or all(c in ('?',x) for c,x in zip(rule.writes,tape))):
                accepted.append(state)
    return accepted


def replay_window_traced(table, rule, state, exit_symbol, *, end_state=None):
    """Replay a bounded window; return (dest_or_None, visited_slots)."""
    outcome, dest, visited = replay_window_outcome(table, rule, state, exit_symbol, end_state=end_state)
    return (dest if outcome is not None else None), visited


def replay_window(table, rule, state, exit_symbol, *, end_state=None):
    """Return the terminal state (or HALT) on success, or None on a rule mismatch."""
    dest, _ = replay_window_traced(table, rule, state, exit_symbol, end_state=end_state)
    return dest


def _coerce_table(table):
    if isinstance(table, str):
        return parse_table(table)
    _validate_table(table)
    return [[None if tr is None else tuple(tr) for tr in row] for row in table]


def mirror_table(table):
    """Mirror a Turing machine table left-to-right (flip move directions L <-> R) for any S >= 2."""
    tbl = _coerce_table(table)
    return [
        [None if tr is None else (tr[0], -tr[1], tr[2]) for tr in row]
        for row in tbl
    ]


def _flip_dir_word(val):
    if val == "left":
        return "right"
    if val == "right":
        return "left"
    return val


def mirror_windows(windows, codes=None):
    """Mirror a sequence of physical or macro windows left-to-right.

    Reverses ``tape`` and ``writes``, reflects ``head``, ``end_head``, and
    ``min_head``/``max_head`` across the window span, and swaps ``left``/``right``
    on ``entry`` and ``out``. When ``codes`` is provided, returns
    ``(mirrored_windows, mirrored_codes)`` with every codeword reversed;
    otherwise returns ``mirrored_windows``.
    """
    mirrored = []
    for w in windows:
        if isinstance(w, dict):
            tape = w["tape"]
            L = len(tape)
            nw = dict(w)
            nw["tape"] = tape[::-1]
            if w.get("writes") is not None:
                nw["writes"] = w["writes"][::-1]
            head = w["head"]
            if type(head) is int:
                nw["head"] = L - 1 - head
            elif isinstance(head, (list, tuple)):
                flipped = [L - 1 - h for h in head]
                nw["head"] = tuple(flipped) if isinstance(head, tuple) else flipped
            if w.get("end_head") is not None:
                nw["end_head"] = L - 1 - w["end_head"]
            if w.get("min_head") is not None or w.get("max_head") is not None:
                lo = 0 if w.get("min_head") is None else w["min_head"]
                hi = L - 1 if w.get("max_head") is None else w["max_head"]
                nw["min_head"] = L - 1 - hi
                nw["max_head"] = L - 1 - lo
            if w.get("entry") is not None:
                nw["entry"] = _flip_dir_word(w["entry"])
            out = w["out"]
            if isinstance(out, str):
                nw["out"] = _flip_dir_word(out)
            elif isinstance(out, (list, tuple)):
                fout = [_flip_dir_word(x) for x in out]
                nw["out"] = tuple(fout) if isinstance(out, tuple) else fout
            mirrored.append(nw)
        elif is_dataclass(w):
            tape = w.tape
            L = len(tape)
            updates = {"tape": tape[::-1]}
            if w.writes is not None:
                updates["writes"] = w.writes[::-1]
            if type(w.head) is int:
                updates["head"] = L - 1 - w.head
            elif isinstance(w.head, (list, tuple)):
                flipped = [L - 1 - h for h in w.head]
                updates["head"] = tuple(flipped) if isinstance(w.head, tuple) else flipped
            if getattr(w, "end_head", None) is not None:
                updates["end_head"] = L - 1 - w.end_head
            if w.min_head is not None or w.max_head is not None:
                lo = 0 if w.min_head is None else w.min_head
                hi = L - 1 if w.max_head is None else w.max_head
                updates["min_head"] = L - 1 - hi
                updates["max_head"] = L - 1 - lo
            if getattr(w, "entry", None) is not None:
                updates["entry"] = _flip_dir_word(w.entry)
            if isinstance(w.out, str):
                updates["out"] = _flip_dir_word(w.out)
            elif isinstance(w.out, (list, tuple)):
                fout = [_flip_dir_word(x) for x in w.out]
                updates["out"] = tuple(fout) if isinstance(w.out, tuple) else fout
            mirrored.append(replace(w, **updates))
        else:
            raise ValueError(f"unsupported window object {w!r}")
    if codes is not None:
        mir_codes = {k: str(v)[::-1] for k, v in codes.items()}
        return mirrored, mir_codes
    return mirrored


def _parse_fill_transition(fill, states, symbols, *, preserve_halts):
    if isinstance(fill, str):
        tr = parse_transition(fill, states, symbols)
    elif isinstance(fill, (tuple, list)) and len(fill) == 3:
        w, d, nq = fill
        if type(w) is not int or not 0 <= w < symbols:
            raise ValueError(f"invalid fill write symbol: {w!r}")
        if type(d) is int and d in (-1, 1):
            mv = d
        elif d in ("L", "R"):
            mv = 1 if d == "R" else -1
        else:
            raise ValueError(f"invalid fill move direction: {d!r}")
        if nq == "Z":
            dst = HALT
        elif isinstance(nq, str):
            dst = state_index(nq)
        elif type(nq) is int:
            dst = nq
        else:
            raise ValueError(f"invalid fill destination: {nq!r}")
        if dst != HALT and not 0 <= dst < states:
            raise ValueError(f"fill destination out of range: {nq!r}")
        tr = (w, mv, dst)
    else:
        raise ValueError(f"invalid fill transition: {fill!r}")
    if tr is None:
        raise ValueError("fill transition cannot be undefined ('---')")
    if preserve_halts and tr[2] == HALT:
        raise ValueError("fill_dead_slots with preserve_halts=True forbids filling with HALT")
    return tr


def fill_dead_slots(table, fill=(0, -1, 0), *, preserve_halts=True):
    """Fill every undefined (``None``) slot in ``table`` with ``fill``.

    Never overwrites existing defined transitions (including halts). When
    ``preserve_halts=True``, forbids choosing a halting ``fill`` transition.
    """
    tbl = _coerce_table(table)
    Q = len(tbl)
    S = len(tbl[0])
    fill_tr = _parse_fill_transition(fill, Q, S, preserve_halts=preserve_halts)
    return [
        [fill_tr if tr is None else tr for tr in row]
        for row in tbl
    ]


def verify_strict_tnf(table, *, max_steps=200_000, check_symbols=True):
    """Verify strict blank-tape execution-order ``1RB``-TNF for any ``S >= 2``.

    Checks that starting from state 0 on blank tape ``0^inf``:
      1. ``table[0][0] == (1, 1, 1)`` (canonical ``1RB`` first step).
      2. Every newly entered state equals the next unused state index ``0, 1, ...``
         (rejecting BFS-ordered or out-of-order state numbering).
      3. When ``check_symbols=True``, every newly written non-blank symbol equals
         the next unused symbol index ``1, 2, ...``.
      4. All ``Q`` states are visited within ``max_steps`` with no undefined hit.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    tbl = _coerce_table(table)
    Q = len(tbl)
    S = len(tbl[0])

    is_1rb = (Q >= 2 and tbl[0][0] == (1, 1, 1))
    dead_slots = [
        (q, s) for q, row in enumerate(tbl) for s, tr in enumerate(row) if tr is None
    ]
    halt_count = sum(tr is not None and tr[2] == HALT for row in tbl for tr in row)

    tape = {}
    q = 0
    h = 0
    seen_q = {0}
    order_q = [0]
    seen_s = {0}
    order_s = [0]
    state_violation = None
    symbol_violation = None
    hit_undefined = None
    halted = False
    steps_traced = 0

    for step_idx in range(max_steps):
        sym = tape.get(h, 0)
        tr = tbl[q][sym]
        if tr is None:
            hit_undefined = (q, sym)
            break
        w, d, nq = tr
        if check_symbols and w not in seen_s:
            expected_s = len(order_s)
            if w != expected_s and symbol_violation is None:
                symbol_violation = {"step": step_idx, "expected": expected_s, "got": w}
            seen_s.add(w)
            order_s.append(w)
        if w:
            tape[h] = w
        else:
            tape.pop(h, None)
        h += d
        steps_traced = step_idx + 1
        if nq == HALT:
            halted = True
            break
        if nq not in seen_q:
            expected_q = len(order_q)
            if nq != expected_q and state_violation is None:
                state_violation = {"step": step_idx, "expected": expected_q, "got": nq}
            seen_q.add(nq)
            order_q.append(nq)
        q = nq
        if len(order_q) == Q and (not check_symbols or len(order_s) == S):
            break

    state_order_ok = state_violation is None
    symbol_order_ok = (symbol_violation is None) if check_symbols else True
    all_states_visited = (len(seen_q) == Q)
    prefix_ok = bool(is_1rb and state_order_ok and symbol_order_ok and hit_undefined is None)
    ok = bool(prefix_ok and all_states_visited)
    return {
        "ok": ok,
        "prefix_ok": prefix_ok,
        "is_1rb": is_1rb,
        "state_order_ok": state_order_ok,
        "symbol_order_ok": symbol_order_ok,
        "all_states_visited": all_states_visited,
        "states": Q,
        "symbols": S,
        "visited_states": len(seen_q),
        "unvisited_states": [i for i in range(Q) if i not in seen_q],
        "visited_symbols": len(seen_s),
        "steps_traced": steps_traced,
        "halted": halted,
        "hit_undefined": hit_undefined,
        "state_order_violation": state_violation,
        "symbol_order_violation": symbol_violation,
        "is_total": len(dead_slots) == 0,
        "halt_count": halt_count,
        "dead_slots": dead_slots,
    }


def canonicalize_tnf(
    table,
    start=0,
    *,
    max_steps=200_000,
    allow_mirror=True,
    permute_symbols=True,
    fill_dead=None,
    require_1rb=True,
):
    """Canonicalize an arbitrary ``S >= 2`` TM to strict execution-order ``1RB``-TNF.

    Traces blank-tape execution from ``start``, optionally mirroring left-to-right
    if the first step moves left, renumbering states in strict visitation order
    ``0, 1, 2, ...``, and (when ``permute_symbols=True``) renumbering non-blank
    symbols in strict first-write order ``1, 2, ..., S-1`` while fixing blank ``0``.
    """
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    tbl = _coerce_table(table)
    Q = len(tbl)
    S = len(tbl[0])
    start_q = start if type(start) is int else state_index(str(start))
    if not 0 <= start_q < Q:
        raise ValueError(f"start state out of range: {start!r}")

    tr0 = tbl[start_q][0]
    if tr0 is None:
        if require_1rb:
            raise ValueError(f"start slot ({state_label(start_q)}0) is undefined")
        mirrored = False
        work = [list(row) for row in tbl]
    else:
        _, d0, _ = tr0
        mirrored = bool(allow_mirror and d0 == -1)
        work = mirror_table(tbl) if mirrored else [list(row) for row in tbl]

    tape = {}
    q = start_q
    h = 0
    state_order = [start_q]
    seen_q = {start_q}
    sym_order = [0]
    seen_s = {0}
    hit_undefined = None
    halted = False
    steps_traced = 0

    for step_idx in range(max_steps):
        sym = tape.get(h, 0)
        tr = work[q][sym]
        if tr is None:
            hit_undefined = (q, sym)
            break
        w, d, nq = tr
        if permute_symbols and w not in seen_s:
            seen_s.add(w)
            sym_order.append(w)
        if w:
            tape[h] = w
        else:
            tape.pop(h, None)
        h += d
        steps_traced = step_idx + 1
        if nq == HALT:
            halted = True
            break
        if nq not in seen_q:
            seen_q.add(nq)
            state_order.append(nq)
        q = nq
        if len(state_order) == Q and (not permute_symbols or len(sym_order) == S):
            break

    unvisited_orig = [i for i in range(Q) if i not in seen_q]
    state_order.extend(unvisited_orig)
    if permute_symbols:
        for s in range(S):
            if s not in seen_s:
                sym_order.append(s)
    else:
        sym_order = list(range(S))

    old_to_new = {old: new for new, old in enumerate(state_order)}
    sym_old_to_new = {old: new for new, old in enumerate(sym_order)}

    new_tbl = []
    dead_slots = []
    for qi, old_q in enumerate(state_order):
        row = []
        for si, old_s in enumerate(sym_order):
            tr = work[old_q][old_s]
            if tr is None:
                dead_slots.append((qi, si))
                row.append(None)
            else:
                w, d, nq = tr
                row.append((sym_old_to_new[w], d, HALT if nq == HALT else old_to_new[nq]))
        new_tbl.append(row)

    filled = False
    if fill_dead is not None:
        new_tbl = fill_dead_slots(new_tbl, fill=fill_dead, preserve_halts=True)
        filled = len(dead_slots) > 0

    is_1rb = (Q >= 2 and new_tbl[0][0] == (1, 1, 1))
    if require_1rb and not is_1rb:
        raise ValueError(
            f"canonicalized table does not start with 1RB (got A0={new_tbl[0][0]!r})"
        )

    ver = verify_strict_tnf(new_tbl, max_steps=max_steps, check_symbols=permute_symbols)
    return {
        "table": format_table(new_tbl),
        "table_compact": format_table(new_tbl, compact=True),
        "raw_table": new_tbl,
        "states": Q,
        "symbols": S,
        "mirrored": mirrored,
        "state_map": old_to_new,
        "state_order": state_order,
        "symbol_map": sym_old_to_new,
        "symbol_order": sym_order,
        "unvisited_count": len(unvisited_orig),
        "unvisited_states": [old_to_new[u] for u in unvisited_orig],
        "dead_slots": dead_slots,
        "dead_slots_filled": filled,
        "is_1rb": is_1rb,
        "strict_tnf": ver["ok"],
        "prefix_tnf": ver["prefix_ok"],
        "is_total": ver["is_total"],
        "halt_count": ver["halt_count"],
        "steps_to_discover": steps_traced,
        "halted_during_trace": halted,
        "hit_undefined": hit_undefined,
    }


def add_canonicalize_subparser(modes) -> None:
    p = modes.add_parser(
        "canonicalize",
        help="canonicalize or verify strict execution-order 1RB-TNF (any S >= 2)",
    )
    p.add_argument("table", help="compact or JSON TM table (or @file JSON with base/table)")
    p.add_argument("--start", default="A", help="start state label or index (default: A)")
    p.add_argument("--max-steps", type=int, default=200_000, help="blank-tape trace cap (default: 200000)")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror left-moving first step to R")
    p.add_argument("--no-permute-symbols", action="store_true", help="keep original symbol indices")
    p.add_argument("--fill-dead", help="fill undefined dead slots with transition token (e.g. 0LA)")
    p.add_argument("--allow-non-1rb", action="store_true", help="do not require A0 = 1RB")
    p.add_argument("--check-only", action="store_true", help="verify existing strict 1RB-TNF without renumbering")


def run_canonicalize_cli(args) -> None:
    tbl_arg = args.table
    if tbl_arg.startswith("@"):
        with open(tbl_arg[1:], encoding="utf-8") as f:
            doc = json.load(f)
        cert = doc.get("certificate", doc) if isinstance(doc, dict) else doc
        tbl_arg = cert.get("base") or cert.get("table") or doc.get("base") or doc.get("table")
        if not tbl_arg:
            raise ValueError("input JSON must contain 'base' or 'table'")
    if args.check_only:
        res = verify_strict_tnf(
            tbl_arg,
            max_steps=args.max_steps,
            check_symbols=not args.no_permute_symbols,
        )
        print(json.dumps(res, separators=(",", ":")), flush=True)
        if not res["ok"]:
            raise SystemExit(1)
        return
    start_val = int(args.start) if args.start.isdigit() else args.start
    res = canonicalize_tnf(
        tbl_arg,
        start=start_val,
        max_steps=args.max_steps,
        allow_mirror=not args.no_mirror,
        permute_symbols=not args.no_permute_symbols,
        fill_dead=args.fill_dead,
        require_1rb=not args.allow_non_1rb,
    )
    out = {k: v for k, v in res.items() if k != "raw_table"}
    print(json.dumps(out, separators=(",", ":")), flush=True)
