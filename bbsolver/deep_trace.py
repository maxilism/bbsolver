"""Optional, separately budgeted trace stage for DeepRun.

Native rows remain authoritative for native methods. A saved trace can supersede
UNKNOWN or a matching HALT_UNVERIFIED only after independent replay in this run.
"""
import hashlib
import math
import os
from pathlib import Path
import re
import time

from . import block_trace, trace_cli


def _sync_dir(path):
    if hasattr(os, 'O_DIRECTORY'):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


class TraceStage:
    def __init__(self, root, seconds, mem_mib=384, actions=90000):
        _require(math.isfinite(seconds) and 0 < seconds <= 86400,
                 '--trace-seconds must be 0 (disabled) or positive and at most 86400')
        _require(32 <= mem_mib <= 65536, '--trace-mem-mib must be in 32..65536')
        _require(1 <= actions <= block_trace.MAX_ACTIONS, 'bad trace action limit')
        self.root = Path(root)
        self.ledger = self.root / 'trace-results.tsv'
        self.proofs = self.root / 'traces'
        self.seconds = float(seconds)
        self.mem_mib = mem_mib
        self.actions = actions
        self.policy = [str(self.seconds), f'mem={mem_mib}', f'actions={actions}']
        self.saved = {}
        self.checked = {}
        self.native = {}

    def load(self, cases, *, audit=False):
        """A killed append is retried. A complete but malformed receipt is an error."""
        self.saved.clear()
        self.checked.clear()
        want = {idx: (table, start) for idx, table, start, _ in cases}
        _require(not self.ledger.is_symlink(), 'trace ledger cannot be a symlink')
        if not self.ledger.exists():
            _require(not audit, 'missing trace-results.tsv')
            return
        with self.ledger.open('rb' if audit else 'rb+') as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    _require(not audit, f"incomplete trace receipt at byte {offset}")
                    stream.truncate(offset)
                    break
                row = line[:-1].removesuffix(b'\r').decode('utf-8').split('\t')
                _require(len(row) == 14 and row[3] == 'V' and row[9] == 'm=trace',
                         f'malformed trace receipt at byte {offset}')
                idx = row[0]
                if idx not in want:
                    _require(not audit, f"unrecognized trace case {idx}")
                    continue
                _require(tuple(row[4:6]) == want[idx], f'trace ledger belongs to another case list at {idx}')
                _require(idx not in self.saved or self.saved[idx][6] == 'UNKNOWN',
                         f'duplicate or superseded trace proof for case {idx}')
                _require(0 < float(row[1]) <= 86400 and 0 <= float(row[2]) < math.inf and
                         re.fullmatch('mem=[0-9]{1,5}', row[12]) and 32 <= int(row[12][4:]) <= 65536 and
                         re.fullmatch('actions=[0-9]{1,7}', row[13]) and
                         1 <= int(row[13][8:]) <= block_trace.MAX_ACTIONS, f'invalid policy for case {idx}')
                if row[6] == 'HALT':
                    _require(row[10] == 'c=block-trace' and re.fullmatch('sha256=[a-f0-9]{64}', row[11]),
                             f'missing proof binding for case {idx}')
                else:
                    _require(row[6:12] == ['UNKNOWN', '-', '-', 'm=trace', 'c=none', 'sha256=-'],
                             f'invalid trace miss for case {idx}')
                self.saved[idx] = row

    def select(self, cases, results):
        """Use the latest native evidence, including later stages from a previous invocation."""
        self.native = {}
        for (idx, _), row in results.items():
            self.native.setdefault(idx, []).append(row)
        todo = []
        for case in cases:
            idx = case[0]
            rows = self.native.get(idx, [])
            if (idx, '0') not in results:
                continue
            old = self.saved.get(idx)
            if old and old[6] == 'HALT':
                todo.append(case)  # recheck all saved claims before crediting them
            elif all(r[6] in ('UNKNOWN', 'HALT_UNVERIFIED') for r in rows):
                if old is None or [old[1], *old[12:]] != self.policy:
                    todo.append(case)
        return todo

    def _check_claim(self, case, result, digest):
        idx, table, start, _ = case
        _require(result.get('verdict') == 'HALT' and result.get('check') == 'block-trace',
                 f'check failed for case {idx}: {result.get("reason", "no checked halt")}')
        _require(result.get('sha256') == digest, f'wrong proof digest for case {idx}')
        args = result['args']
        _require(isinstance(args, list) and len(args) == 2 and
                 all(isinstance(n, str) and re.fullmatch('0|[1-9][0-9]*', n) for n in args),
                 'invalid trace clock or population')
        for native in self.native[idx]:
            if native[6] != 'UNKNOWN':
                _require(native[6] in ('HALT', 'HALT_UNVERIFIED') and native[7:9] == args,
                         f'native and trace claims disagree for case {idx}')
        return args

    def _persist(self, digest, data):
        """Concurrent identical discoveries may share one content-addressed witness."""
        self.proofs.mkdir(exist_ok=True)
        _require(not self.proofs.is_symlink(), 'trace directory cannot be a symlink')
        path = self.proofs / (digest + '.trace')
        try:
            trace_cli._publish(path, data)
        except FileExistsError:
            pass
        _require(path.is_file() and not path.is_symlink(), 'invalid proof file')
        with path.open('rb') as stream:
            _require(stream.read(len(data) + 1) == data, 'conflicting stored witness')
        _sync_dir(self.proofs)
        _sync_dir(self.root)

    def _commit(self, row, lock):
        with lock:
            with self.ledger.open('a', encoding='utf-8', newline='') as stream:
                stream.write('\t'.join(row) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            _sync_dir(self.root)
            self.saved[row[0]] = row

    def _invoke(self, case, deadline, mode, **extra):
        _, table, start, _ = case
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return dict(verdict='UNKNOWN', reason='trace deadline')
        opts = dict(mode=mode, table=table, start=start, max_work=10_000_000,
                    mem_mib=self.mem_mib, **extra)
        result = trace_cli.isolated_worker(opts, remaining)
        if time.monotonic() > deadline:
            return dict(verdict='UNKNOWN', reason='trace deadline')
        return result

    def replay(self, case):
        """Recheck one positive receipt. This never invokes discovery or writes data."""
        idx = case[0]
        old = self.saved[idx]
        digest = old[11].split('=', 1)[1]
        path = self.proofs / (digest + '.trace')
        _require(not self.proofs.is_symlink() and path.is_file() and not path.is_symlink(),
                 f'missing or invalid witness for case {idx}')
        result = self._invoke(case, time.monotonic() + self.seconds, 'check-trace', file=str(path))
        args = self._check_claim(case, result, digest)
        _require(old[7:9] == args, f'trace receipt mismatch for case {idx}')

    def run_case(self, case, lock):
        idx, table, start, _ = case
        old = self.saved.get(idx)
        if old and old[6] == 'HALT':
            self.replay(case)
            with lock:
                self.checked[idx] = old
            return

        began = time.monotonic()
        deadline = began + self.seconds
        response = self._invoke(case, deadline, 'propose', widths=[2, 6, 4], max_actions=self.actions)
        _require(response['verdict'] in ('UNKNOWN', 'PROPOSAL'),
                 f'proposal failed for {idx}: {response.get("reason", "invalid response")}')
        if response['verdict'] == 'PROPOSAL':
            # This second worker never imports the proposal generator.
            text = response['witness']
            data = text.encode('ascii')
            digest = hashlib.sha256(data).hexdigest()
            response = self._invoke(case, deadline, 'check-text', witness=text)
        if response['verdict'] == 'UNKNOWN':
            fields = ['UNKNOWN', '-', '-', 'm=trace', 'c=none', 'sha256=-']
        elif response['verdict'] == 'HALT':
            args = self._check_claim(case, response, digest)
            header = text.partition('\n')[0].split()
            _require(len(header) == 7 and header[:3] == ['BBTRACE1', table, start]
                     and header[5:] == args, 'trace header disagrees with checker')
            self._persist(digest, data)
            fields = ['HALT', *args, 'm=trace', 'c=block-trace', 'sha256=' + digest]
        else:
            raise RuntimeError(f'trace worker failed for {idx}: {response.get("reason", "invalid response")}')
        wall = time.monotonic() - began
        row = [idx, self.policy[0], f'{wall:.6f}', 'V', table, start] + fields + self.policy[1:]
        self._commit(row, lock)
        if row[6] == 'HALT':
            with lock:
                self.checked[idx] = row

    def audit(self, cases):
        """Read-only check of all positive trace entries against the complete case list."""
        self.load(cases, audit=True)
        want = {idx: (table, start) for idx, table, start, _ in cases}
        self.native = {}
        with (self.root / 'results.tsv').open(encoding='utf-8') as stream:
            for line in stream:
                row = line.rstrip('\n').split('\t')
                _require(line.endswith('\n') and len(row) >= 7, 'incomplete native row')
                idx = row[0]
                if idx in self.saved:
                    _require(row[3] == 'V' and tuple(row[4:6]) == want[idx],
                             f'native identity conflict for case {idx}')
                    self.native.setdefault(idx, []).append(row)
        count = 0
        for case in cases:
            idx = case[0]
            if idx in self.saved:
                _require(any(r[1] == '0' for r in self.native.get(idx, ())),
                         f'missing native probe for case {idx}')
                if self.saved[idx][6] == 'HALT':
                    self.replay(case)
                    count += 1
        return dict(trace_certified=count, trace_misses=len(self.saved) - count)
