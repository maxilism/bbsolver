"""Canonical state references for tables, profiles, proofs and witnesses.

A..Y = 0..24, a..z = 25..50, [51], [52], ... are zero-based indices.
Z is reserved for the halt destination; it can never name a live state.
"""
import re

ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYabcdefghijklmnopqrstuvwxyz'
HALT = -1
# One spelling per index, including in pin dictionaries (no [0] or [051]).
STATE_PATTERN = r'(?:[A-Ya-z]|\[(?:5[1-9]|[6-9][0-9]|[1-9][0-9]{2,})\])'
_STATE = re.compile(STATE_PATTERN)
SLOT = re.compile(fr'({STATE_PATTERN})([0-9]|\*)')
INSTRUCTION = re.compile(fr'(?:---|[0-9][LR](?:Z|{STATE_PATTERN}))')


def is_state(ref):
    return isinstance(ref, str) and _STATE.fullmatch(ref) is not None


def state_index(ref):
    if isinstance(ref, str) and len(ref) == 1:
        q = ALPHABET.find(ref)
        if q >= 0:
            return q
    elif is_state(ref):
        return int(ref[1:-1])
    raise ValueError(f'invalid live state label: {ref!r}')


def state_label(q):
    if type(q) is not int or q < 0:
        raise ValueError(f'invalid live state index: {q!r}')
    return ALPHABET[q] if q < len(ALPHABET) else f'[{q}]'


def dest_label(q):
    return 'Z' if q == HALT else state_label(q)
