"""Run one selected proposer and return its candidate as ASCII proof text."""
import os
import sys


def main():
    # Reserve a private copy of the pipe for the result before importing
    # the proposer. Redirect file descriptor 1 so even native writes to
    # stdout miss that pipe. The private descriptor closes on exec.
    with os.fdopen(os.dup(1), 'wb') as pipe:
        os.dup2(2, 1)
        from .trace_cli import _isolate_memory
        name, table, start, memory, fingerprint = sys.argv[1:]
        _isolate_memory(int(memory))
        from .block_trace import MAX_BYTES
        from .proposers import _fingerprint, _resolve
        try:
            entry = _resolve(name)
            if _fingerprint(entry) != fingerprint:
                return 1
            text = entry.load()(table, start)
            if text is None:
                return 3
            if type(text) is not str or len(text) > MAX_BYTES or not text.isascii():
                return 4
            pipe.write(text.encode('ascii'))
            return 0
        except MemoryError:
            return 5
        except BaseException:
            # Even a plug-in calling sys.exit(0) has failed to return a proposal.
            return 1


if __name__ == '__main__':
    raise SystemExit(main())
