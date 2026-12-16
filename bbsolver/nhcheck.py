"""Pure-Python reference checker for halting / non-halting verdict streams.

It shares no code with the C provers (``csrc/nh_decide.c``, ``csrc/nh_far.c``) or with the C checker
(``csrc/nh_certcheck.c``): tables are parsed here, tapes are dicts, sets are Python sets.  It is slow but
short; use it on samples and on every individually reported machine, and the C checker on bulk streams.

Stream format (tab separated), all verdicts for the BLANK two-way tape and the given start state:

    V  <table>  <start>  HALT       steps ones       halts at exactly `steps` (halting transition counted)
    V  <table>  <start>  NH_GRAPH                    no halting transition reachable in the state graph
    V  <table>  <start>  NH_CYCLER  t0 t1            configuration(t1) == configuration(t0)
    V  <table>  <start>  NH_TC      side t0 t1       translated cycler
    V  <table>  <start>  NH_NGRAM   n k nL nR nM [B] followed by the lines L, R, M   (closed position set)
    V  <table>  <start>  NH_REPWL   len T nodes      followed by the line W           (repeated word list)
    V  <table>  <start>  NH_FAR     orient N         followed by the line F           (finite automata reduction)
    V  <table>  <start>  UNKNOWN    ...              not a claim; reported as UNK

The soundness argument for every certificate kind is in docs/deciders.md.  A malformed certificate is a
FAIL, never an exception that escapes: every check runs under ``python -O`` unchanged (no ``assert``).
"""
import sys


class CertError(ValueError):
    """Malformed table or certificate text."""


def parse(tbl):
    """'1RB1LA_...' -> list of rows [(write, move, next)], next = -1 for halt.  Two symbols, states A..H."""
    m = []
    for row in tbl.split("_"):
        if len(row) != 6:
            raise CertError("each state needs two 3-character transitions")
        r = []
        for b in (0, 1):
            t = row[3 * b:3 * b + 3]
            if t == "---":
                r.append((1, 1, -1))
                continue
            if t[0] not in "01" or t[1] not in "LR":
                raise CertError(f"bad transition {t!r}")
            if t[2] == "Z":
                nx = -1
            elif "A" <= t[2] <= "H":
                nx = ord(t[2]) - 65
            else:
                raise CertError(f"bad next state in {t!r}")
            r.append((int(t[0]), 1 if t[1] == "R" else -1, nx))
        m.append(r)
    if not 1 <= len(m) <= 8 or any(nx >= len(m) for r in m for (_, _, nx) in r):
        raise CertError("state count or next state out of range")
    return m


def run(m, st, steps, *, checkpoints=None):
    """Yield (i, state, head, tape-dict) at i = 0..steps or just the requested checkpoints.

    The tape is live. Every transition is executed and a halt always stops the run,
    even if the halting step itself was not requested.
    """
    tape, h, q = {}, 0, st
    if checkpoints is None or 0 in checkpoints:
        yield 0, q, h, tape
    for i in range(1, steps + 1):
        w, d, q = m[q][tape.get(h, 0)]
        if w:
            tape[h] = 1
        else:
            tape.pop(h, None)
        h += d
        if checkpoints is None or i in checkpoints:
            yield i, q, h, tape
        if q < 0:
            return


def chk_halt(m, st, steps, ones):
    last = next(run(m, st, steps, checkpoints=(steps,)), None)
    return last is not None and last[0] == steps and last[1] < 0 and len(last[3]) == ones


def chk_graph(m, st):
    seen, todo = {st}, [st]
    while todo:
        q = todo.pop()
        for (_, _, nq) in m[q]:
            if nq < 0:
                return False
            if nq not in seen:
                seen.add(nq)
                todo.append(nq)
    return True


def chk_cycler(m, st, t0, t1):
    if not 0 <= t0 < t1:
        return False
    snap = None
    for i, q, h, tape in run(m, st, t1, checkpoints=(t0, t1)):
        if q < 0:
            return False
        if i == t0:
            snap = (q, h, dict(tape))
        if i == t1:
            return snap == (q, h, tape)
    return False


def chk_tc(m, st, side, t0, t1):
    if not 0 < t0 < t1 or side not in ("L", "R"):
        return False
    sg = 1 if side == "L" else -1          # direction pointing back into the visited tape
    # In the inward coordinate sg*h either side sets a record at a new minimum.
    frontier = peak = 0
    snap = None
    for i, q, h, tape in run(m, st, t1):
        if q < 0:
            return False
        pos = sg * h
        rec = pos < frontier
        if rec:
            frontier = pos
        if i == t0:
            if not rec:
                return False
            peak = pos
            snap = (q, h, dict(tape))
        if i > t0 and pos > peak:
            peak = pos
        if i == t1:
            if not rec or q != snap[0]:
                return False
            depth = peak - sg * snap[1]
            return all(snap[2].get(snap[1] + sg * k, 0) == tape.get(h + sg * k, 0) for k in range(depth + 1))
    return False


#: longest history the certificate format can hold: the symbol field of a local configuration is 17 bits wide
#: (bits 3..19) and an augmented symbol takes 1 + 4k bits.  With k >= 5 the oldest visit would overlap the phase
#: field (bits 20..), and a closure check that cannot tell the two apart does not follow the machine.
MAX_HISTORY = 4


def _ngram_bounds(n, k, B):
    return (n >= 1 and 0 <= k <= MAX_HISTORY and 1 <= B <= 15
            and n * (1 + 4 * k) <= (60 if B == 1 else 56))


def chk_ngram(m, st, n, k, Lset, Rset, Mset, B=1):
    """n-grams carry (position of head-nearest cell) mod B in bits 60..63; a local configuration's first field is
    state | symbol<<3 | (head position mod B)<<20."""
    if not _ngram_bounds(n, k, B):
        return False
    bits = 1 + 4 * k
    if any(g < 0 for g in Lset) or any(g < 0 for g in Rset) or any(min(t) < 0 for t in Mset):
        return False
    gmask, symmask = (1 << (n * bits)) - 1, (1 << bits) - 1
    keybits = (n - 1) * bits
    keymask, histmask = (1 << keybits) - 1, (1 << (4 * k)) - 1
    if any((ph << 60) not in Lset or (ph << 60) not in Rset for ph in range(B)) or (st, 0, 0) not in Mset:
        return False
    if any((g & gmask) | ((g >> 60) << 60) != g or (g >> 60) >= B for g in Lset | Rset):
        return False
    ext = ({}, {})
    for z, S in enumerate((Lset, Rset)):
        for g in S:
            ext[z].setdefault((g >> 60, g & keymask), []).append((g & gmask) >> keybits)
    for (qs, L, R) in Mset:
        q, sym, ph = qs & 7, (qs >> 3) & 0x1FFFF, qs >> 20
        bit = sym & 1
        if q >= len(m) or sym & ~symmask or ph >= B or L & ~gmask or R & ~gmask:
            return False
        w, d, nq = m[q][bit]
        if nq < 0:
            return False
        wsym = w | (((((sym >> 1) << 4) | (1 + 2 * q + bit)) & histmask) << 1)
        if d > 0:
            pushed = ((L << bits) | wsym) & gmask
            if (pushed | (ph << 60)) not in Lset:
                return False
            nph, key = (ph + 1) % B, R >> bits
            for x in ext[1].get(((ph + 2) % B, key), ()):
                if (nq | ((R & symmask) << 3) | (nph << 20), pushed, (x << keybits) | key) not in Mset:
                    return False
        else:
            pushed = ((R << bits) | wsym) & gmask
            if (pushed | (ph << 60)) not in Rset:
                return False
            nph, key = (ph - 1) % B, L >> bits
            for x in ext[0].get(((ph - 2) % B, key), ()):
                if (nq | ((L & symmask) << 3) | (nph << 20), (x << keybits) | key, pushed) not in Mset:
                    return False
    return True


def chk_repwl(m, st, ln, T, cfgs):
    """cfgs: set of config strings  <state><dir>|<left stack>|<right stack>  (see docs/deciders.md)."""
    if not 1 <= ln <= 24 or T < 1 or (chr(65 + st) + ">||") not in cfgs:
        return False
    bound = len(m) * ln * (1 << ln) + 1

    def parse_stack(t):
        out = []
        for it in (t.split(",") if t else []):
            w, c = it.split(":")
            if len(w) != ln or not set(w) <= {"0", "1"}:
                raise CertError("bad RepWL word")
            # Counts allow zero padding, but all-zero counts and empty fields must fail.
            cnt = None if c == "+" else num(c.lstrip("0"))
            out.append((w, cnt))
        return out

    def push(stack, w):
        if stack and stack[0][0] == w:
            c = stack[0][1]
            c = None if (c is None or c + 1 >= T) else c + 1
            return [(w, c)] + stack[1:]
        if not stack and set(w) == {"0"}:
            return stack
        return [(w, None if 1 >= T else 1)] + stack

    def show(q, d, L, R):
        def f(S):
            return ",".join(w + ":" + ("+" if c is None else str(c)) for w, c in S)
        return chr(65 + q) + (">" if d else "<") + "|" + f(L) + "|" + f(R)

    for cfg in cfgs:
        head, lt, rt = cfg.split("|")
        if len(head) != 2 or head[1] not in "<>" or not 0 <= ord(head[0]) - 65 < len(m):
            raise CertError("bad RepWL configuration head")
        q, d = ord(head[0]) - 65, head[1] == ">"
        stacks = [parse_stack(lt), parse_stack(rt)]
        z = 1 if d else 0
        S = stacks[z]
        if not S:
            opts = [("0" * ln, S)]
        elif S[0][1] is None:
            opts = [(S[0][0], S), (S[0][0], ([(S[0][0], T - 1)] if T > 1 else []) + S[1:])]
        else:
            opts = [(S[0][0], ([(S[0][0], S[0][1] - 1)] if S[0][1] > 1 else []) + S[1:])]
        for blk, rest in opts:
            cells, pos, qq, outcome = list(map(int, blk)), (0 if d else ln - 1), q, 2
            # Long in-block cycles can take billions of steps at width 24.
            # Compare the complete configuration to one doubling checkpoint.
            checkpoint = 64
            saved_q = -1
            for tick in range(bound):
                if tick >= 64:
                    if qq == saved_q and pos == saved_pos and cells == saved_cells:
                        break  # deterministic repeat, no exit or halt
                    if tick == checkpoint:
                        saved_q, saved_pos, saved_cells = qq, pos, cells.copy()
                        checkpoint *= 2
                w, mv, nq = m[qq][cells[pos]]
                cells[pos] = w
                pos += mv
                if nq < 0:
                    outcome = 1
                    break
                qq = nq
                if pos < 0 or pos >= ln:
                    outcome = 0
                    break
            if outcome == 1:
                return False
            if outcome == 2:
                continue
            neww = "".join(map(str, cells))
            ns = [None, None]
            ns[z] = rest
            ns[1 - z] = stacks[1 - z]
            exr = pos >= ln
            if exr:
                ns[0] = push(ns[0], neww)
            else:
                ns[1] = push(ns[1], neww)
            if show(qq, exr, ns[0], ns[1]) not in cfgs:
                return False
    return True


def chk_far(m, st, orient, N, fields):
    """fields = [delta, T0 rows, T1 rows, accept]; NFA state = q*Q+f, sink = N*Q (see docs/deciders.md)."""
    Q = len(m)
    if orient not in ("L", "R") or not 1 <= N <= 10 or N * Q + 1 > 64 or len(fields) != 4:
        return False
    if orient == "R":
        m = [[(w, -d, nq) for (w, d, nq) in row] for row in m]
    S, sink = N * Q + 1, N * Q
    ds = fields[0]
    if len(ds) != 2 * N or any(not ("0" <= ch < chr(48 + N)) for ch in ds):
        return False
    delta = [[int(ds[2 * q]), int(ds[2 * q + 1])] for q in range(N)]
    T = [[_hex(x) for x in fields[1 + b].split(",", S)] for b in (0, 1)]
    acc = _hex(fields[3])
    if any(len(T[b]) != S or any(x < 0 or x >> S for x in T[b]) for b in (0, 1)) or acc < 0 or acc >> S:
        return False
    if delta[0][0] != 0 or not (acc >> sink & 1) or not (T[0][sink] >> sink & 1) or not (T[1][sink] >> sink & 1):
        return False
    if any(bool(T[0][x] & acc) != bool(acc >> x & 1) for x in range(S)):
        return False
    for f in range(Q):
        for r in (0, 1):
            w, d, t = m[f][r]
            for q in range(N):
                row = T[r][q * Q + f]
                if t < 0:
                    if not (row >> sink & 1):
                        return False
                elif d > 0:
                    if not (row >> (delta[q][w] * Q + t) & 1):
                        return False
                else:
                    for b in (0, 1):
                        img = 0
                        for y in range(S):
                            if T[b][q * Q + t] >> y & 1:
                                img |= T[w][y]
                        if img & ~T[r][delta[q][b] * Q + f]:
                            return False
    return not (acc >> st & 1)


#: tags of the certificate body lines that follow each verdict line, in order
BODY_TAGS = {"NH_NGRAM": "LRM", "NH_REPWL": "W", "NH_FAR": "F"}
BODY_LINES = {k: len(v) for k, v in BODY_TAGS.items()}
#: number of arguments of each verdict; a line with missing or extra arguments is refused
ARITY = {"HALT": (2,), "NH_GRAPH": (0,), "NH_CYCLER": (2,), "NH_TC": (3,), "NH_NGRAM": (5, 6), "NH_REPWL": (3,),
         "NH_FAR": (2,)}


def num(text):
    """A number of a verdict line: plain decimal digits, no sign, no blanks, no leading zero, below 2^63.  The
    line is echoed verbatim on acceptance, so only the canonical spelling of a number may be accepted."""
    if not text or not text.isascii() or not text.isdigit() or (len(text) > 1 and text[0] == "0"):
        raise CertError(f"not a canonical number: {text[:40]!r}")
    if len(text) > 19:
        raise CertError("number out of range")
    value = int(text)
    if value >= 1 << 63:
        raise CertError("number out of range")
    return value


def _hex(text):
    """Unsigned 64-bit body field. Python's int() alone also accepts signs and underscores."""
    if not text or text.strip("0123456789abcdefABCDEF") or len(text.lstrip("0")) > 16:
        raise CertError("bad hexadecimal field")
    return int(text, 16)


def _line_text(line):
    return line[:-2] if line.endswith("\r\n") else line.removesuffix("\n")


def _body_fields(line, tag, maxsplit=-1):
    fields = _line_text(line).split("\t", maxsplit)
    if fields.pop(0) != tag:
        raise CertError("bad body tag")
    return fields


def check_record(fields, body):
    """fields: the split verdict line ['V', table, start, verdict, args...]; body: its certificate lines.
    Returns True (accepted), False (rejected or malformed) or None (UNKNOWN: nothing was claimed)."""
    try:
        tbl, stc, verdict, args = fields[1], fields[2], fields[3], fields[4:]
        if fields[0] != "V" or len(body) != BODY_LINES.get(verdict, 0):
            return False
        m = parse(tbl)
        st = ord(stc) - 65
        if len(stc) != 1 or not 0 <= st < len(m):
            return False
        if verdict == "UNKNOWN":
            if any(not x.isascii() or not x.isprintable() for x in args):
                return False
            return None
        if len(args) not in ARITY.get(verdict, ()):
            return False                  # unknown verdict kind, or missing / extra arguments: never accepted
        if verdict == "HALT":
            return chk_halt(m, st, num(args[0]), num(args[1]))
        if verdict == "NH_GRAPH":
            return chk_graph(m, st)
        if verdict == "NH_CYCLER":
            return chk_cycler(m, st, num(args[0]), num(args[1]))
        if verdict == "NH_TC":
            return chk_tc(m, st, args[0], num(args[1]), num(args[2]))
        if verdict == "NH_NGRAM":
            lL, lR, lM = body
            n, k = num(args[0]), num(args[1])
            B = num(args[5]) if len(args) > 5 else 1
            sizes = tuple(map(num, args[2:5]))
            if not _ngram_bounds(n, k, B):
                return False
            Ls = {_hex(x) for x in _body_fields(lL, "L")}
            Rs = {_hex(x) for x in _body_fields(lR, "R")}
            Ms = set()
            for x in _body_fields(lM, "M"):
                qs, left, right = x.split(":", 2)
                Ms.add((_hex(qs), _hex(left), _hex(right)))
            if sizes != (len(Ls), len(Rs), len(Ms)) or sizes != tuple(line.count("\t") for line in body):
                return False
            return chk_ngram(m, st, n, k, Ls, Rs, Ms, B)
        if verdict == "NH_REPWL":
            (lW,) = body
            ln, T = num(args[0]), num(args[1])
            num(args[2])
            if not 1 <= ln <= 24 or T < 1:
                return False
            words = set(_body_fields(lW, "W"))
            if len(words) != num(args[2]) or len(words) != lW.count("\t"):
                return False
            return chk_repwl(m, st, ln, T, words)
        if verdict == "NH_FAR":
            (lF,) = body
            return chk_far(m, st, args[0], num(args[1]), _body_fields(lF, "F", 5))
        return False                      # unknown verdict kind: never accepted
    except (ValueError, IndexError, TypeError, OverflowError):
        return False


def check_stream(lines):
    """Check a verdict stream.  Yields (tag, fields) with tag in OK / FAIL / UNK and fields = the verdict line
    split on tabs without its leading 'V'.  Lines that are not verdict lines or certificate bodies are skipped,
    except decider error lines ('E ...'), which are reported as FAIL.  A certificate body that is cut short
    fails its own verdict only: the line that should have been a body line is examined again as a new record."""
    it = iter(lines)
    pending = None
    while True:
        line = pending if pending is not None else next(it, None)
        pending = None
        if line is None:
            return
        if line.startswith("E"):
            yield "FAIL", _line_text(line).split("\t")[1:]
            continue
        if not line.startswith("V"):
            continue
        line = _line_text(line)
        f = line.split("\t")
        if (not line.isascii() or not line.replace("\t", "").isprintable() or f[0] != "V" or len(f) < 4
                or not 1 <= len(f[1]) <= 79 or len(f[2]) != 1 or not 1 <= len(f[3]) <= 15):
            yield "FAIL", ["parse"] + f                    # like the compiled checker: a broken verdict line counts
            continue
        body, complete = [], True
        for tag in BODY_TAGS.get(f[3], ""):
            nxt = next(it, None)
            if nxt is None or nxt[:1] != tag:
                pending, complete = nxt, False
                break
            body.append(nxt)
        ok = check_record(f, body) if complete else False
        yield ("UNK" if ok is None else "OK" if ok else "FAIL"), f[1:]


def main(argv=None):
    nok = nfail = nunk = 0
    for tag, f in check_stream(sys.stdin):
        nok += tag == "OK"
        nfail += tag == "FAIL"
        nunk += tag == "UNK"
        row = "\t".join([tag] + f)
        if tag == "FAIL":
            # A failed header must stay one diagnostic even for splitlines() readers.
            row = "".join(c if c == "\t" or c.isprintable() else c.encode("unicode_escape").decode("ascii")
                          for c in row)
        print(row)
    sys.stderr.write(f"nhcheck: OK={nok} FAIL={nfail} UNK={nunk}\n")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
