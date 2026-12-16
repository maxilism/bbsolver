/*
 * tmsim.c -- literal Turing-machine simulator with a growable two-way tape (shared library).
 *
 * Any number of states, 2..10 symbols, arbitrary initial tape, head position and start state.  The run is
 * resumable: tm_run(ctx, n) executes at most n further transitions.  Semantics are those of the Python
 * reference interpreter (machine.simulate_traced):
 *   - a halting transition writes, moves, counts as one step and ends the run (status HALT);
 *   - an undefined slot ends the run with zero extra steps (status UNDEFINED), even when the step budget
 *     is exhausted at the same moment;
 *   - min/max head are not updated by the move of a halting transition.
 *
 * Build: gcc -O2 -shared -fPIC -o tmsim.so tmsim.c
 */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { ST_RUNNING = 0, ST_HALT = 1, ST_UNDEFINED = 2, ST_TAPE_LIMIT = 3 };

typedef struct { uint8_t write; int8_t move; int32_t next; } Tr; /* next row offset, -1 halt, -2 undefined */

typedef struct {
    int nstates, nsymbols;
    Tr* tr;
    uint8_t* tape;            /* cell x is tape[x - lo], valid for lo <= x < lo + size */
    int64_t lo, size, max_cells;
    int64_t head, min_head, max_head, steps;
    int64_t touch_lo, touch_hi;   /* cells that may be non-blank lie in [touch_lo, touch_hi] */
    int32_t state, status;
} Ctx;

static int grow(Ctx* c, int64_t x, int64_t mn, int64_t mx) {
    while (x < c->lo || x >= c->lo + c->size) {
        if (c->size >= c->max_cells) {
            int64_t a = mn < c->touch_lo ? mn : c->touch_lo;
            int64_t b = mx > c->touch_hi ? mx : c->touch_hi;
            if (b - a + 1 > c->size) return 0;
            if (x < c->lo) {
                int64_t shift = c->lo + c->size - 1 - b;
                memmove(c->tape + shift, c->tape, (size_t)(c->size - shift));
                memset(c->tape, 0, (size_t)shift);
                c->lo -= shift;
            } else {
                int64_t shift = a - c->lo;
                memmove(c->tape, c->tape + shift, (size_t)(c->size - shift));
                memset(c->tape + c->size - shift, 0, (size_t)shift);
                c->lo += shift;
            }
            return 1;
        }
        int64_t nsize = c->size > c->max_cells / 2 ? c->max_cells : c->size * 2;
        if ((uint64_t)nsize > SIZE_MAX) return 0;
        uint8_t* nt = calloc((size_t)nsize, 1);
        if (!nt) return 0;
        int64_t shift = (x < c->lo) ? nsize - c->size : 0;
        memcpy(nt + shift, c->tape, (size_t)c->size);
        free(c->tape);
        c->tape = nt; c->lo -= shift; c->size = nsize;
    }
    return 1;
}

Ctx* tm_new(int nstates, int nsymbols, const int32_t* write, const int32_t* move, const int32_t* next,
            const uint8_t* init, int64_t init_len, int64_t head, int32_t start, int64_t max_cells) {
    if (nstates < 1 || nsymbols < 2 || nsymbols > 10 || start < 0 || start >= nstates || init_len < 0) return NULL;
    if (nstates > INT_MAX / nsymbols || (size_t)nstates > SIZE_MAX / sizeof(Tr) / nsymbols) return NULL;
    int64_t a = head < 0 ? head : 0, b = head > init_len ? head : init_len;
    /* A custom limit also applies to the initial window. Very small
       windows can omit the normal growth reserve. */
    if (max_cells < 1) return NULL;
    if (max_cells < 1024) {
        b = head > init_len - 1 ? head : init_len - 1;
        if (b >= a + max_cells) return NULL;
    }
    /* Check 2*(b-a+1)+64 <= max_cells before subtracting a possibly extreme head. */
    if (max_cells >= 1024 && b >= a + (max_cells - 64) / 2) return NULL;
    int64_t need = b - a + 1, size = 1024;
    while (size < 2 * need + 64) {
        if (size > INT64_MAX / 2 || (uint64_t)size > SIZE_MAX / 2) return NULL;
        size *= 2;
    }
    if (size > max_cells) size = max_cells;
    Ctx* c = calloc(1, sizeof(Ctx));
    if (!c) return NULL;
    c->nstates = nstates; c->nsymbols = nsymbols;
    c->tr = malloc(sizeof(Tr) * (size_t)nstates * (size_t)nsymbols);
    if (!c->tr) { free(c); return NULL; }
    for (int i = 0; i < nstates * nsymbols; i++) {
        if (next[i] >= nstates || next[i] < -2 || (next[i] != -2 && (write[i] < 0 || write[i] >= nsymbols ||
            (move[i] != 1 && move[i] != -1)))) { free(c->tr); free(c); return NULL; }
        c->tr[i].write = (uint8_t)write[i]; c->tr[i].move = (int8_t)move[i];
        c->tr[i].next = next[i] < 0 ? next[i] : next[i] * nsymbols;
    }
    c->max_cells = max_cells;
    c->tape = calloc((size_t)size, 1);
    if (!c->tape) { free(c->tr); free(c); return NULL; }
    c->size = size; c->lo = a - (size - need) / 2;
    for (int64_t i = 0; i < init_len; i++) {
        if (init[i] >= nsymbols) { free(c->tape); free(c->tr); free(c); return NULL; }
        c->tape[i - c->lo] = init[i];
    }
    c->touch_lo = 0; c->touch_hi = init_len - 1;
    c->head = c->min_head = c->max_head = head;
    c->state = start; c->status = ST_RUNNING; c->steps = 0;
    return c;
}

void tm_free(Ctx* c) { if (c) { free(c->tape); free(c->tr); free(c); } }

/* A self-loop on a uniform span visits each cell once, in order, and never
   changes state. Execute only whole matching blocks, within both limits.
   memcpy tolerates unaligned cells; repeated bytes are endian-independent. */
static int64_t scan(uint8_t* tape, int64_t size, int64_t cell, int64_t left, Tr t) {
    int64_t n = t.move > 0 ? size - cell : cell + 1;
    if (n > left) n = left;
    uint64_t match = UINT64_C(0x0101010101010101) * tape[cell];
    int64_t k = 0;
    while (n - k >= 8) {
        uint8_t* p = tape + (t.move > 0 ? cell + k : cell - k - 7);
        uint64_t block;
        memcpy(&block, p, sizeof(block));
        if (block != match) break;
        memset(p, t.write, sizeof(block));
        k += 8;
    }
    return k;
}

/* A per-call direct-mapped cache. Store excursions relative to the window
   start, including its exit at -1 or 8. No pointer is formed on exit. */
enum { SLOTS = 256, BLOCK = 8, MAX_MOVES = 64 };
typedef struct {
    uint64_t before, after;
    int32_t row, next;
    int8_t begin, end, delta, low, high, moves;
} Segment;

/* The key determines every action until the first exit. Leave terminal
   transitions to the scalar interpreter, including any final probe. */
static int cached(const Tr* tr, uint8_t* tape, int64_t size, int64_t* cell,
                  int32_t* row, int64_t* left, int64_t* mn, int64_t* mx) {
    if (*left < MAX_MOVES || *cell < 3 || *cell - 3 > size - BLOCK) return 0;
    Segment cache[SLOTS];
    /* No valid tape byte equals 0xff. Compare the key before any fields. */
    memset(cache, 0xff, sizeof(cache));
    int offset = 3;
    int64_t p = *cell, todo = *left, lo = p, hi = p;
    int32_t r = *row;
    int work = 0, active = 1;
    while (todo >= MAX_MOVES && p >= offset && p - offset <= size - BLOCK) {
        /* Sample the first 4096 steps. Charge three per lookup and two
           per uncached transition. Stop if scalar execution looks cheaper. */
        if (*left - todo >= 4096 && work > 4096) { active = 0; break; }
        int64_t begin = p - offset;
        uint8_t* start = tape + begin;
        uint64_t key;
        memcpy(&key, start, BLOCK);
        unsigned hash = (key * UINT64_C(0x9e3779b97f4a7c15)) >> 56;
        Segment* s = cache + (uint8_t)(hash + ((unsigned)r ^ ((unsigned)r >> 8)) + 17 * offset);
        if (*left - todo < 4096) work += 3;
        if (s->before == key && s->row == r && s->begin == offset) {
            memcpy(start, &s->after, BLOCK);
            r = s->next;
            if (begin + s->low < lo) lo = begin + s->low;
            if (begin + s->high > hi) hi = begin + s->high;
            p += s->delta;
            offset = s->end;
            todo -= s->moves;
            continue;
        }
        /* A late uniform sweep is better served by scan(). */
        Tr first = tr[r + start[offset]];
        if (first.next == r && key == UINT64_C(0x0101010101010101) * start[offset] &&
            (first.move > 0 ? size - begin >= 2 * BLOCK : begin >= BLOCK) &&
            memcmp(start, start + first.move * BLOCK, BLOCK) == 0) {
            active = 0; break;
        }
        int pos = offset, low = pos, high = pos, moves = 0;
        int32_t initial = r;
        do {
            Tr t = tr[r + start[pos]];
            if (t.next < 0) break;
            start[pos] = t.write;
            pos += t.move; r = t.next; moves++;
            if (pos < low) low = pos;
            if (pos > high) high = pos;
        } while ((unsigned)pos < BLOCK && moves < MAX_MOVES);
        if (*left - todo < 4096) work += 2 * moves;
        todo -= moves;
        p = begin + pos;
        if (begin + low < lo) lo = begin + low;
        if (begin + high > hi) hi = begin + high;
        if ((unsigned)pos < BLOCK && moves < MAX_MOVES) break;
        s->before = key;
        memcpy(&s->after, start, BLOCK);
        s->row = initial; s->next = r;
        s->low = low; s->high = high;
        s->begin = offset; s->delta = pos - offset; s->moves = moves;
        offset = moves < 4 || moves == MAX_MOVES ? 3 : (pos < 0 ? BLOCK - 1 : 0);
        s->end = offset;
    }
    if (*left - todo < MAX_MOVES) active = 0;
    *cell = p; *row = r; *left = todo;
    if (lo < *mn) *mn = lo;
    if (hi > *mx) *mx = hi;
    return active;
}

/* run at most `budget` further transitions; returns the status (ST_RUNNING = budget used up) */
int tm_run(Ctx* c, int64_t budget) {
    if (c->status != ST_RUNNING) return c->status;
    if (budget < 0 || budget > INT64_MAX - c->steps) return -1;
    const Tr* tr = c->tr; const int S = c->nsymbols;
    int64_t head = c->head, steps = c->steps, mn = c->min_head, mx = c->max_head;
    int32_t row = c->state * S;
    int status = ST_RUNNING;
    /* Keep short runs and early uniform sweeps on the ordinary path.
       A negative probe disables caching for the rest of this call. */
    int64_t probe = budget >= 65536 ? budget - 2048 : -1;
    for (;;) {
        if (head < c->lo || head >= c->lo + c->size) {
            if (tr[row].next == -2) { status = ST_UNDEFINED; break; }
            if (!budget) break;
            if (!grow(c, head, mn, mx)) { status = ST_TAPE_LIMIT; break; }
        }
        /* A left exit can take the offset to -1. Never form a pointer before the tape. */
        int64_t cell = head - c->lo;
        uint8_t* tape = c->tape;
        uint64_t size = (uint64_t)c->size;
        int64_t left = budget, lmn = cell, lmx = cell;
        int outside = 0;
        for (;;) {
            /* Probe between groups of scalar transitions to keep short
               runs and machines without sweeps on the ordinary path. */
            if (left >= 8) {
                Tr t = tr[row + tape[cell]];
                if (t.next == row) {
                    int64_t k = scan(tape, c->size, cell, left, t);
                    if (k >= 16) probe = -1;
                    cell += t.move * k; left -= k;
                    if (cell < lmn) lmn = cell; else if (cell > lmx) lmx = cell;
                    if ((uint64_t)cell >= size) { outside = 1; break; }
                }
            }
            if (left <= probe) {
                int active = cached(tr, tape, c->size, &cell, &row, &left, &lmn, &lmx);
                probe = active && left >= MAX_MOVES ? left : -1;
                if ((uint64_t)cell >= size) { outside = 1; break; }
            }
            int64_t stop = left > 16 ? left - 16 : 0;
            for (;;) {
                Tr t = tr[(size_t)row + tape[cell]];
                if (t.next == -2) { status = ST_UNDEFINED; break; }   /* checked before the budget */
                if (left == stop) break;
                tape[cell] = t.write;
                cell += t.move; left--;
                row = t.next;
                if (row < 0) { status = ST_HALT; break; }
                if (cell < lmn) lmn = cell; else if (cell > lmx) lmx = cell;
                if ((uint64_t)cell >= size) { outside = 1; break; }
            }
            if (left == 0 || outside || status != ST_RUNNING) break;
        }
        steps += budget - left; budget = left;
        if (c->lo + lmn < mn) mn = c->lo + lmn;
        if (c->lo + lmx > mx) mx = c->lo + lmx;
        head = c->lo + cell;
        if (status != ST_RUNNING) break;
        if (!outside) break;                                    /* budget used up on a defined slot */
        /* go round again even with budget 0: the slot under the head may be undefined */
    }
    c->head = head; c->steps = steps; c->min_head = mn; c->max_head = mx;
    c->state = row < 0 ? -1 : row / S; c->status = status;
    if (mn < c->touch_lo) c->touch_lo = mn;
    if (mx > c->touch_hi) c->touch_hi = mx;
    return status;
}

/* out: status, state, steps, head, min_head, max_head, ones, nonblank, word_lo, word_len (cells of the
 * smallest interval holding every non-blank cell; word_len = 0 for a blank tape) */
void tm_stats(const Ctx* c, int64_t* out) {
    int64_t ones = 0, nonblank = 0, wlo = 0, whi = -1;
    int64_t a = c->touch_lo - 1, b = c->touch_hi + 1;      /* a halting move may write one cell beyond min/max */
    if (a < c->lo) a = c->lo;
    if (b >= c->lo + c->size) b = c->lo + c->size - 1;
    for (int64_t x = a; x <= b; x++) {
        uint8_t v = c->tape[x - c->lo];
        if (v) { if (!nonblank) wlo = x; whi = x; nonblank++; if (v == 1) ones++; }
    }
    out[0] = c->status; out[1] = c->state; out[2] = c->steps; out[3] = c->head;
    out[4] = c->min_head; out[5] = c->max_head; out[6] = ones; out[7] = nonblank;
    out[8] = wlo; out[9] = nonblank ? whi - wlo + 1 : 0;
}

/* copy cells [from, from + n) into buf; cells outside the allocated window are blank */
void tm_read(const Ctx* c, int64_t from, int64_t n, uint8_t* buf) {
    for (int64_t i = 0; i < n; i++) {
        int64_t x = from + i;
        buf[i] = (x < c->lo || x >= c->lo + c->size) ? 0 : c->tape[x - c->lo];
    }
}
