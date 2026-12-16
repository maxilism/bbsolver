/*
 * Run a batch of machines on blank tapes using the format in _batch_c.py.
 * Each call owns its scratch space and returns observations in input order.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define BB_API __declspec(dllexport)
#else
#define BB_API
#endif

/* These limits match batch.py and bound the size calculations below. */
enum {
    MAX_BATCH = 4096, MAX_STATES = 256, MAX_SYMBOLS = 10,
    MAX_SLOTS = 1048576, MAX_STEPS = 1000000
};
enum { OK, INVALID, NO_MEMORY };
enum { LIMIT, HALT, UNDEFINED, NORMALIZED };
enum { EXPLICIT_Z = -1, MISSING = -2, INSERTED_Z = -3 };

typedef struct {
    int32_t status, steps, state, head, ones, nonblank;
} Observation;

/* Each action stores the change in both symbol counts and the destination
 * row offset (at most 255 * 10). Negative offsets mark terminal actions. */
typedef struct {
    int16_t next;
    int8_t move;
    uint8_t write;
    int16_t ones, nonblank;
} Action;

static int decode(Action *table, const int16_t *src, int32_t states,
                  int32_t symbols, int normalize) {
    int32_t read = 0;
    for (int32_t i = 0; i < states * symbols; ++i, src += 3) {
        int32_t write = src[0], move = src[1], next = src[2];
        if (write < 0 || write >= symbols || (move != 1 && move != -1) ||
            next < MISSING || next >= states)
            return INVALID;
        if (next == MISSING && normalize) {
            write = 1;
            move = 1;
            next = INSERTED_Z;
        }
        table[i] = (Action){
            (int16_t)(next < 0 ? next : next * symbols), (int8_t)move, (uint8_t)write,
            (int16_t)((write == 1) - (read == 1)),
            (int16_t)((write != 0) - (read != 0))
        };
        if (++read == symbols) read = 0;
    }
    return OK;
}

typedef struct {
    uint8_t *cell;
    int32_t row, ones, nonblank;
} Cursor;

typedef struct {
    Action table[MAX_STATES * MAX_SYMBOLS];
    uint8_t *origin;
    int32_t symbols, steps;
    Cursor cursor;
    int32_t index;
} Lane;

static inline void advance(Cursor *c, const Action *a) {
    *c->cell = a->write;
    c->cell += a->move;
    c->ones += a->ones;
    c->nonblank += a->nonblank;
    c->row = a->next;
}

/* The starting row, head offset and eight bytes determine every move up
 * to the first window exit. Cap a segment at 64 moves so confined loops
 * also produce entries. The two count deltas fit in signed bytes. */
enum { CACHE_BUDGET = 1024, CACHE_SLOTS = 256, WINDOW = 8, OFFSET = 3, MAX_MOVES = 64 };
typedef struct {
    uint64_t before, after;
    int16_t row, next;
    int8_t delta, moves, ones, nonblank;
    int8_t begin, end;
} Segment;

/* Return zero to resume a poorly cached run in the paired interpreter. */
static int run_blocks(Lane *lane, int32_t budget) {
    Cursor c = lane->cursor;
    int32_t steps = 0, work = 0;
    /* Do not initialize the cache for machines that halt right away. */
    for (; steps < 16; ++steps) {
        const Action *a = &lane->table[c.row + *c.cell];
        if (a->next < 0) goto done;
        advance(&c, a);
    }
    Segment cache[CACHE_SLOTS];
    /* Every byte of a valid window is a symbol in 0..9. */
    memset(cache, 0xff, sizeof(cache));
    int offset = OFFSET;
    while (budget - steps >= MAX_MOVES) {
        /* Estimate the cost in paired moves. Very short segments and
         * frequent misses can both make literal execution cheaper. */
        if (steps >= 4096 && work > steps) {
            lane->cursor = c;
            lane->steps = steps;
            return 0;
        }
        work += 3;
        /* At least 64 moves remain, so the whole window is on the tape.
         * memcpy works for unaligned windows and either byte order. */
        uint8_t *start = c.cell - offset;
        uint64_t key;
        memcpy(&key, start, WINDOW);
        unsigned hash = (key * UINT64_C(0x9e3779b97f4a7c15)) >> 56;
        uint8_t slot = (uint8_t)(hash + c.row + 17 * offset);
        Segment *s = cache + slot;
        if (s->before == key && s->row == c.row && s->begin == offset) {
            memcpy(start, &s->after, WINDOW);
            c.row = s->next;
            c.cell += s->delta;
            c.ones += s->ones;
            c.nonblank += s->nonblank;
            offset = s->end;
            steps += s->moves;
            continue;
        }
        Cursor before = c;
        int moves = 0;
        do {
            const Action *a = &lane->table[c.row + *c.cell];
            if (a->next < 0) {
                steps += moves;
                goto done;
            }
            advance(&c, a);
            ++moves;
        } while ((size_t)(c.cell - start) < WINDOW && moves < MAX_MOVES);
        steps += moves;
        work += 2 * moves;
        s->before = key;
        memcpy(&s->after, start, WINDOW);
        s->row = before.row;
        s->next = c.row;
        s->delta = c.cell - before.cell;
        s->moves = moves;
        s->ones = c.ones - before.ones;
        s->nonblank = c.nonblank - before.nonblank;
        s->begin = offset;
        /* Continue a sweep at the near edge of the next window. Center
         * instead after short reversals and confined segments. */
        if (moves < 4 || moves == MAX_MOVES) offset = OFFSET;
        else offset = c.cell < start ? WINDOW - 1 : 0;
        s->end = offset;
    }
done:
    lane->cursor = c;
    lane->steps = steps;
    return 1;
}

/* Interleave two machines so one CPU can overlap their tape reads.
 * Both machines have the same budget, so the older one sets the limit
 * for this pair. Leave any terminal action for finish(). */
static Lane *run_pair(Lane *old, Lane *fresh, int32_t budget) {
    Cursor x = old->cursor, y = fresh->cursor;
    int32_t steps = 0, remaining = budget - old->steps;
    Lane *ready = old;
    while (steps < remaining) {
        const Action *a = &old->table[x.row + *x.cell];
        const Action *b = &fresh->table[y.row + *y.cell];
        if (a->next < 0) break;
        if (b->next < 0) {
            ready = fresh;
            break;
        }
        advance(&x, a);
        advance(&y, b);
        ++steps;
    }
    old->cursor = x;
    old->steps += steps;
    fresh->cursor = y;
    fresh->steps += steps;
    return ready;
}

/* The first machine to finish a pair needs at most one more step.
 * The last machine in a batch can use its full remaining budget. */
static void finish(Lane *lane, int32_t budget, Observation *out, uint8_t *keep) {
    int32_t steps = lane->steps, status = LIMIT;
    Cursor c = lane->cursor;
    for (;;) {
        const Action *a = &lane->table[c.row + *c.cell];
        /* Probe the current slot even at step zero or the exact limit.
         * An inserted 1RZ still needs one step to execute. */
        if (a->next == MISSING) {
            status = UNDEFINED;
            break;
        }
        if (steps == budget) break;
        advance(&c, a);
        ++steps;
        if (c.row < 0) {
            status = c.row == EXPLICIT_Z ? HALT : NORMALIZED;
            break;
        }
    }
    lane->steps = steps;
    lane->cursor = c;
    if (keep) {
        keep[lane->index] = status == LIMIT;
    } else {
        int32_t state = c.row < 0 ? EXPLICIT_Z : c.row / lane->symbols;
        int32_t head = (int32_t)(c.cell - lane->origin);
        out[lane->index] = (Observation){status, steps, state, head, c.ones, c.nonblank};
    }
}

/* Each table starts with (states, symbols) followed by row-major triples
 * (write, move, destination), with -2 for a missing destination.
 * The output is either a full observation or one survival byte per table. */
static int32_t batch(const int16_t *src, int32_t nwords, int32_t count,
                     int32_t budget, int32_t normalize, Observation *out, uint8_t *keep) {
    if (!src || (!out && !keep) || count < 1 || count > MAX_BATCH ||
        nwords < 0 || nwords > 2 * count + 3 * MAX_SLOTS ||
        budget < 0 || budget > MAX_STEPS || (normalize != 0 && normalize != 1))
        return INVALID;

    /* Unit moves imply |head| <= steps <= budget, including the final probe.
     * All counts, lengths and offsets fit in signed 32 bits under these caps. */
    size_t span = (size_t)budget * 2 + 1;
    size_t width = count > 1 ? 2 : 1;
    uint8_t *tape = calloc(width, span);
    if (!tape) return NO_MEMORY;
    Lane *lanes = malloc(width * sizeof(*lanes));
    if (!lanes) {
        free(tape);
        return NO_MEMORY;
    }
    lanes[0].origin = tape + budget;
    if (width == 2) lanes[1].origin = tape + span + budget;
    Lane *pending = NULL, *fresh = lanes;
    int32_t rc = INVALID;
    for (int32_t i = 0; i < count; ++i) {
        if (nwords < 2) goto done;
        int32_t states = src[0], symbols = src[1];
        if (states < 1 || states > MAX_STATES || symbols < 2 || symbols > MAX_SYMBOLS)
            goto done;
        int32_t length = 2 + 3 * states * symbols;
        if (length > nwords || decode(fresh->table, src + 2, states, symbols, normalize) != OK)
            goto done;
        src += length;
        nwords -= length;
        fresh->cursor = (Cursor){fresh->origin, 0, 0, 0};
        fresh->steps = 0;
        fresh->symbols = symbols;
        fresh->index = i;

        /* Long runs on small tables can reuse segments of tape history.
         * Large tables often thrash the cache. For them and short runs,
         * interleave two machines, reusing whichever lane finishes first.
         * Output positions always follow input order. */
        Lane *ready;
        if (budget >= CACHE_BUDGET && states * symbols <= CACHE_SLOTS &&
            run_blocks(fresh, budget)) {
            ready = fresh;
        } else if (!pending) {
            pending = fresh;
            fresh = lanes + 1;
            continue;
        } else {
            /* A cache fallback may have executed more than the pending
             * machine. The more advanced run sets the paired limit. */
            if (pending->steps < fresh->steps) {
                Lane *swap = pending;
                pending = fresh;
                fresh = swap;
            }
            ready = run_pair(pending, fresh, budget);
            if (ready == pending) pending = fresh;
            fresh = ready;
        }
        finish(ready, budget, out, keep);
        if (ready->cursor.nonblank && i + 1 < count) {
            /* Clear only the cells this run could have reached. */
            int32_t radius = ready->steps;
            memset(ready->origin - radius, 0, (size_t)radius * 2 + 1);
        }
    }
    if (pending) finish(pending, budget, out, keep);
    if (nwords == 0) rc = OK;
done:
    free(lanes);
    free(tape);
    return rc;
}

BB_API int32_t bb_run_batch(const int16_t *src, int32_t nwords, int32_t count,
                            int32_t budget, int32_t normalize, Observation *out) {
    return batch(src, nwords, count, budget, normalize, out, NULL);
}

BB_API int32_t bb_filter_batch(const int16_t *src, int32_t nwords, int32_t count,
                               int32_t budget, int32_t normalize, uint8_t *keep) {
    return batch(src, nwords, count, budget, normalize, NULL, keep);
}
