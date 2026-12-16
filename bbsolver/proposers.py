"""Run a selected BBTRACE1 proposer under a deadline and check its output separately."""
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

GROUP = 'bbsolver.proposers.v1'
# Installed plug-in names cannot contain a colon, keeping these names distinct.
_BUILTINS = {
    'builtin:bulk': 'bbsolver._trace_bulk:propose',
    'builtin:tails': 'bbsolver._trace_tails:propose',
}
_NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}')


def add_subparsers(modes):
    modes.add_parser('plugins', help='list installed block-trace proposers without importing them')
    p = modes.add_parser('propose', help='run one explicit proposer and replay its witness')
    p.add_argument('name', help=', '.join(_BUILTINS) + ' or an exact name from plugins')
    p.add_argument('table', help='binary table with 1 to 8 states')
    p.add_argument('--start', default='A')
    p.add_argument('--out', required=True, help='new file for the checked BBTRACE1 witness')
    p.add_argument('--seconds', type=float, default=10, help='combined proposal and replay deadline')
    p.add_argument('--mem-mib', type=int, default=384, help='address space per worker where supported')


def _entries():
    # Listing entry points reads package metadata without importing the plug-ins.
    from importlib.metadata import entry_points
    return entry_points(group=GROUP)


def _resolve(name):
    if name in _BUILTINS:
        from importlib.metadata import EntryPoint
        return EntryPoint(name=name, value=_BUILTINS[name], group=GROUP)
    if not _NAME.fullmatch(name):
        raise ValueError('invalid proposer name')
    matches = [entry for entry in _entries() if entry.name == name]
    if not matches:
        raise ValueError('unknown proposer name')
    if len(matches) != 1:
        raise ValueError('duplicate proposer name')
    return matches[0]


def _fingerprint(entry):
    return hashlib.sha256(entry.value.encode('utf-8')).hexdigest()


def _proposal(args, fingerprint, deadline, limit):
    """Read a bounded candidate from the child, leaving the verdict to replay."""
    flags = ['-O'] if sys.flags.optimize else []
    cmd = [sys.executable, '-B', *flags, '-m', 'bbsolver._proposal_worker',
           args.name, args.table, args.start, str(args.mem_mib), fingerprint]
    if time.monotonic() >= deadline:
        return None
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, cwd=Path(__file__).resolve().parent.parent) as proc:
        # A deadline must cover a stalled read as well as a stalled process exit.
        timer = threading.Timer(max(0, deadline - time.monotonic()), proc.kill)
        timer.start()
        try:
            data = proc.stdout.read(limit + 1)
            if len(data) > limit:
                proc.kill()
                return 4, b''
            return proc.wait(), data
        finally:
            timer.cancel()


def _attempt(args, fingerprint, deadline):
    from . import block_trace, trace_cli
    proposal = _proposal(args, fingerprint, deadline, block_trace.MAX_BYTES)
    if proposal is None or time.monotonic() >= deadline:
        return dict(verdict='UNKNOWN', reason='proposal deadline')
    code, data = proposal
    if code in (3, 5):
        return dict(verdict='UNKNOWN', reason='no proposal' if code == 3 else 'proposal memory limit')
    if code == 4 or (code == 0 and not data.isascii()):
        return dict(verdict='REJECTED', reason='expected ASCII BBTRACE1 text within the size limit')
    if code:
        return dict(verdict='ERROR', reason='proposer failed to load or run')
    # Use only the proposed text. The core chooses every checker option.
    text = data.decode('ascii')
    options = dict(mode='check-text', table=args.table, start=args.start, witness=text,
                   max_work=10_000_000, mem_mib=args.mem_mib)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return dict(verdict='UNKNOWN', reason='replay deadline')
    result = trace_cli.isolated_worker(options, remaining)
    if time.monotonic() >= deadline:
        return dict(verdict='UNKNOWN', reason='replay deadline')
    if result['verdict'] == 'HALT':
        digest = hashlib.sha256(data).hexdigest()
        header = text.partition('\n')[0].split()
        if (result.get('check') != 'block-trace' or result.get('sha256') != digest or
                len(header) != 7 or header[:3] != ['BBTRACE1', args.table, args.start] or
                header[5:] != result.get('args')):
            raise ValueError('inconsistent checked witness')
        trace_cli._publish(args.out, data)
        result['file'] = args.out
    return result


def run_cli(args, emit):
    if args.mode == 'plugins':
        counts = Counter(e.name for e in _entries())
        valid = sorted(n for n in counts if _NAME.fullmatch(n))
        emit(dict(group=GROUP, proposers=[n for n in valid if counts[n] == 1],
                  duplicates=[n for n in valid if counts[n] > 1],
                  invalid=sum(c for n, c in counts.items() if not _NAME.fullmatch(n))))
        return
    from . import block_trace
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 86400:
        raise ValueError('--seconds must be positive and at most 86400')
    if not 32 <= args.mem_mib <= 65536:
        raise ValueError('--mem-mib must be in 32..65536')
    block_trace.parse(args.table, args.start)
    if os.path.lexists(args.out):
        raise ValueError('trace output already exists')
    deadline = time.monotonic() + args.seconds
    entry = _resolve(args.name)
    result = _attempt(args, _fingerprint(entry), deadline)
    emit(dict(proposer=args.name, table=args.table, start=args.start, **result))
    if result['verdict'] != 'HALT':
        raise SystemExit(3 if result['verdict'] == 'UNKNOWN' else 1)
