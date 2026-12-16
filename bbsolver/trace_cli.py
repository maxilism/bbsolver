"""Optional block-trace discovery and replay, isolated from the literal HALT stream."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from ._witness import publish as _publish


def add_subparsers(modes):
    from .cli.certificates import add_certificate_input

    check = modes.add_parser('check-trace', help='check a BBTRACE1 blank-tape halt')
    find = modes.add_parser('discover-trace', help='discover, check and save a BBTRACE1 blank-tape halt')
    for parser in (check, find):
        parser.add_argument('table', help='binary table with 1 to 8 states')
        parser.add_argument('--start', default='A')
        parser.add_argument('--seconds', type=float, default=10, help='worker deadline including verification')
        parser.add_argument('--mem-mib', type=int, default=384, help='worker address-space limit where supported')
        parser.add_argument('--max-work', type=int, default=10_000_000,
                            help='total plain actions across all replay vertices')
    add_certificate_input(check, 'saved BBTRACE1 witness', path_type=str)
    find.add_argument('--out', metavar='FILE', required=True, help='new file for the checked trace')
    find.add_argument('--widths', nargs='+', type=int, default=[2, 6, 4], help='initial widths, tried in order')
    find.add_argument('--max-actions', type=int, default=90000, help='plain action budget per initial width')


def _isolate_memory(mib):
    try:
        import resource
    except ImportError:
        return False
    if not hasattr(resource, 'RLIMIT_AS'):
        return False
    limit = mib << 20
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    for value in (soft, hard):
        if value != resource.RLIM_INFINITY:
            limit = min(limit, value)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except (ValueError, OSError):
        # Some platforms expose a constant without supporting this limit.
        return False
    return True


def _worker(options):
    from . import block_trace
    table, start = options['table'], options['start']
    block_trace.parse(table, start)
    mode = options['mode']
    discovery = mode in ('discover-trace', 'propose')
    if discovery:
        # Replay workers must stay independent of the proposal generator.
        from .trace_search import propose
        text = propose(table, start, options['widths'], options['max_actions'])
        if text is None:
            return dict(verdict='UNKNOWN', reason='no witness in search budget')
        if mode == 'propose':
            block_trace.budget(len(text) <= block_trace.MAX_BYTES)
            return dict(verdict='PROPOSAL', witness=text)
    elif mode == 'check-text':
        text = options['witness']
    else:
        with open(options['file'], 'rb') as stream:
            data = stream.read(block_trace.MAX_BYTES + 1)
        block_trace.budget(len(data) <= block_trace.MAX_BYTES)
        text = data.decode('ascii')
    pair = block_trace.verify(text, table, start, max_work=options['max_work'])
    result = dict(verdict='HALT', check='block-trace', args=list(pair),
                  sha256=hashlib.sha256(text.encode('ascii')).hexdigest())
    if discovery:
        result['witness'] = text
    return result


def _main():
    from .block_trace import Limit
    options = json.load(sys.stdin)
    try:
        limited = _isolate_memory(options['mem_mib'])
        result = _worker(options)
        result['memory_limited'] = limited
    except (MemoryError, Limit):
        result = dict(verdict='UNKNOWN', reason='memory or replay limit')
    except ValueError as exc:
        result = dict(verdict='REJECTED', reason=str(exc))
    except OSError as exc:
        result = dict(verdict='ERROR', reason=str(exc))
    print(json.dumps(result))


def isolated_worker(options, seconds):
    """Run this build even if the caller's working directory contains another solver."""
    if 'file' in options:
        options = dict(options, file=os.path.abspath(options['file']))
    flags = ['-O'] if sys.flags.optimize else []
    cmd = [sys.executable, '-B', *flags, '-m', 'bbsolver.trace_cli']
    try:
        process = subprocess.run(cmd, input=json.dumps(options), capture_output=True, text=True,
                                 timeout=seconds, cwd=Path(__file__).resolve().parent.parent)
        if process.returncode:
            result = dict(verdict='ERROR', reason=f'trace worker exited {process.returncode}')
        else:
            result = json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        result = dict(verdict='UNKNOWN', reason='worker deadline')
    return result


def run_cli(args, emit):
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 86400:
        raise ValueError('--seconds must be positive and at most 86400')
    if not 32 <= args.mem_mib <= 65536 or not 1 <= args.max_work <= 10**10:
        raise ValueError('bad memory or replay budget')
    if args.mode == 'discover-trace':
        if not 1 <= args.max_actions <= 2_000_000 or not 1 <= len(args.widths) <= 32:
            raise ValueError('bad action or width budget')
        if any(w < 1 or w > 4096 for w in args.widths):
            raise ValueError('widths must be in 1..4096')
        if os.path.lexists(args.out):
            raise ValueError('trace output already exists')
    result = isolated_worker(vars(args), args.seconds)
    if result['verdict'] == 'HALT' and args.mode == 'discover-trace':
        data = result.pop('witness').encode('ascii')
        if hashlib.sha256(data).hexdigest() != result['sha256']:
            raise ValueError('inconsistent witness digest')
        _publish(args.out, data)
        result['file'] = args.out
    emit(dict(table=args.table, start=args.start, **result))
    if result['verdict'] != 'HALT':
        raise SystemExit(3 if result['verdict'] == 'UNKNOWN' else 1)


if __name__ == '__main__':
    _main()
