/*
 * nh_certcheck.c -- independent certificate checker for the verdict stream of nh_decide -c.
 *
 * Shares no code with nh_decide.c.  Every verdict is re-derived from the table text alone:
 *   HALT steps ones        re-simulate, must halt at exactly `steps` with `ones` ones on tape
 *   NH_GRAPH               recompute state-graph reachability, no halting transition reachable
 *   NH_CYCLER t0 t1        re-simulate, configuration(t1) == configuration(t0), no halt before t1
 *   NH_TC side t0 t1       re-simulate, both times are record-breaking on `side`, same state, and
 *                          the tape windows [record, record +- D] agree (D = largest excursion in (t0,t1])
 *   NH_NGRAM n k .. [B]    L / R / M lines must form a closed position set (see docs/deciders.md)
 *   NH_REPWL len T nodes   W line must be a closed set of repeated-word-list configurations (see docs/deciders.md)
 *   NH_FAR orient N        F line must be a DFA + NFA recognising a predecessor-closed set of configurations that
 *                          contains every halting configuration and not the blank start (see docs/deciders.md)
 * Output: one line per verdict:  OK|FAIL|UNK <tab> table <tab> start <tab> verdict <tab> params...
 * Exit status 1 if any FAIL.
 *
 * Build: gcc -O2 -o nh_certcheck nh_certcheck.c
 */
#define _GNU_SOURCE
#include <stdio.h>
#include "checked_alloc.h"
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

typedef struct { int wr[8][2], mv[8][2], nx[8][2]; int nstates; } Machine;

static int load_machine(const char* s, Machine* m) {
    int q = 0, i = 0;
    /* Exactly one spelling per machine (the accepted line is echoed verbatim): rows of two transitions joined by
     * single '_'; a transition is [01][LR][A-HZ] or "---" (halt; counted like 1RZ). */
    while (s[i]) {
        if (q > 0) { if (s[i] != '_') return 0; i++; }
        if (q >= 8) return 0;
        for (int b = 0; b < 2; b++) {
            char c0 = s[i]; if (!c0) return 0;
            char c1 = s[i + 1]; if (!c1) return 0;
            char c2 = s[i + 2]; if (!c2) return 0;
            if (c0 == '-') {
                if (c1 != '-' || c2 != '-') return 0;
                m->wr[q][b] = 1; m->mv[q][b] = 1; m->nx[q][b] = -1;
            } else {
                if ((c0 != '0' && c0 != '1') || (c1 != 'L' && c1 != 'R')) return 0;
                m->wr[q][b] = c0 - '0'; m->mv[q][b] = (c1 == 'R') ? 1 : -1;
                if (c2 == 'Z') m->nx[q][b] = -1;
                else if (c2 >= 'A' && c2 <= 'H') m->nx[q][b] = c2 - 'A';
                else return 0;
            }
            i += 3;
        }
        q++;
    }
    m->nstates = q;
    for (int a = 0; a < q; a++) for (int b = 0; b < 2; b++) if (m->nx[a][b] >= q) return 0;
    return q > 0;
}

/* growable two-way tape: cell x lives at c[x + org]; grows by doubling so memory follows the visited span */
typedef struct { uint8_t* c; int64_t org, size; } Tape;
static void tape_new(Tape* t) { t->size = 1024; t->org = 512; t->c = bb_calloc((size_t)t->size, 1); }
static void tape_free(Tape* t) { free(t->c); }
static uint8_t* tape_at(Tape* t, int64_t x) {
    while (x + t->org < 0 || x + t->org >= t->size) {
        int64_t nsize = t->size * 2, shift = t->size / 2;
        uint8_t* nc = bb_calloc((size_t)nsize, 1);
        memcpy(nc + shift, t->c, (size_t)t->size);
        free(t->c); t->c = nc; t->org += shift; t->size = nsize;
    }
    return &t->c[x + t->org];
}
static int tape_read(const Tape* t, int64_t x) { int64_t i = x + t->org; return (i < 0 || i >= t->size) ? 0 : t->c[i]; }
static void tape_copy(Tape* dst, const Tape* src) {
    dst->size = src->size; dst->org = src->org; dst->c = bb_malloc((size_t)src->size, 1); memcpy(dst->c, src->c, (size_t)src->size);
}

static int check_halt(const Machine* m, int st, int64_t steps, int64_t ones) {
    Tape t; tape_new(&t);
    int64_t h = 0, cnt = 0; int q = st, ok = 0;
    for (int64_t i = 1; i <= steps; i++) {
        uint8_t* cell = tape_at(&t, h); int b = *cell;
        cnt += m->wr[q][b] - b; *cell = (uint8_t)m->wr[q][b];
        h += m->mv[q][b];
        int nq = m->nx[q][b];
        if (nq < 0) { ok = (i == steps && cnt == ones); break; }
        q = nq;
    }
    tape_free(&t);
    return ok;
}

static int check_graph(const Machine* m, int st) {
    int seen[8] = {0}, stack[8], sp = 0;
    seen[st] = 1; stack[sp++] = st;
    while (sp) {
        int q = stack[--sp];
        for (int b = 0; b < 2; b++) {
            int nq = m->nx[q][b];
            if (nq < 0) return 0;
            if (!seen[nq]) { seen[nq] = 1; stack[sp++] = nq; }
        }
    }
    return 1;
}

static int check_cycler(const Machine* m, int st, int64_t t0, int64_t t1) {
    if (!(0 <= t0 && t0 < t1)) return 0;
    Tape t, snap = {0}; tape_new(&t);
    int64_t h = 0, h0 = 0, lo = 0, hi = 0; int q = st, q0 = -1, ok = 0;
    for (int64_t i = 0; i <= t1; i++) {
        if (i == t0) { tape_copy(&snap, &t); h0 = h; q0 = q; }
        if (i == t1) {
            ok = (q == q0 && h == h0);
            for (int64_t x = lo; x <= hi && ok; x++) if (tape_read(&snap, x) != tape_read(&t, x)) ok = 0;
            break;
        }
        uint8_t* cell = tape_at(&t, h); int b = *cell;
        *cell = (uint8_t)m->wr[q][b];
        h += m->mv[q][b];
        if (h < lo) lo = h;
        if (h > hi) hi = h;
        int nq = m->nx[q][b];
        if (nq < 0) break;
        q = nq;
    }
    free(snap.c); tape_free(&t);
    return ok;
}

static int check_tc(const Machine* m, int st, char side, int64_t t0, int64_t t1) {
    if (!(0 < t0 && t0 < t1) || (side != 'L' && side != 'R')) return 0;
    Tape t, snap = {0}; tape_new(&t);
    int64_t h = 0, lo = 0, hi = 0, p0 = 0, far = 0; int q = st, q0 = -1, ok = 0;
    for (int64_t i = 1; i <= t1; i++) {
        uint8_t* cell = tape_at(&t, h); int b = *cell;
        *cell = (uint8_t)m->wr[q][b];
        h += m->mv[q][b];
        int nq = m->nx[q][b];
        if (nq < 0) break;
        q = nq;
        int rec = (side == 'L') ? (h < lo) : (h > hi);
        if (h < lo) lo = h;
        if (h > hi) hi = h;
        if (i > t0) { if (side == 'L') { if (h > far) far = h; } else { if (h < far) far = h; } }
        if (i == t0) {
            if (!rec) break;
            tape_copy(&snap, &t);
            p0 = h; q0 = q; far = h;
        }
        if (i == t1) {
            if (!rec || q != q0) break;
            int64_t D = (side == 'L') ? (far - p0) : (p0 - far);
            if (D < 0) break;
            ok = 1;
            for (int64_t k = 0; k <= D && ok; k++) {
                int64_t a = (side == 'L') ? (p0 + k) : (p0 - k), c = (side == 'L') ? (h + k) : (h - k);
                if (tape_read(&snap, a) != tape_read(&t, c)) ok = 0;
            }
        }
    }
    free(snap.c); tape_free(&t);
    return ok;
}

/* ---- n-gram CPS closure check ---- */
typedef struct { uint64_t key, x; } KX;
typedef struct { uint32_t qs; uint64_t L, R; } MC;
static int cmp_u64(const void* a, const void* b) { uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b; return x < y ? -1 : x > y; }
static int cmp_kx(const void* a, const void* b) {
    const KX* x = a; const KX* y = b;
    if (x->key != y->key) return x->key < y->key ? -1 : 1;
    return x->x < y->x ? -1 : x->x > y->x;
}
static int cmp_mc(const void* a, const void* b) {
    const MC* x = a; const MC* y = b;
    if (x->qs != y->qs) return x->qs < y->qs ? -1 : 1;
    if (x->L != y->L) return x->L < y->L ? -1 : 1;
    return x->R < y->R ? -1 : x->R > y->R;
}

/* Body numbers are unsigned hexadecimal. Check overflow before shifting, and
 * leave the caller at the delimiter so it can enforce the entire grammar. */
static int read_hex(const char** pp, uint64_t* out) {
    const char* p = *pp;
    uint64_t v = 0;
    for (;;) {
        unsigned digit;
        if (*p >= '0' && *p <= '9') digit = *p - '0';
        else if (*p >= 'a' && *p <= 'f') digit = *p - 'a' + 10;
        else if (*p >= 'A' && *p <= 'F') digit = *p - 'A' + 10;
        else break;
        if (v > UINT64_MAX >> 4) return 0;
        v = (v << 4) | digit;
        p++;
    }
    if (p == *pp) return 0;
    *out = v; *pp = p;
    return 1;
}

static size_t parse_u64_list(const char* line, uint64_t** out, int* bad) {
    size_t n = 0, cap = 256; uint64_t* v = bb_malloc(cap, sizeof(uint64_t));
    const char* p = line + 1;
    while (*p) {
        uint64_t x;
        if (*p++ != '\t' || !read_hex(&p, &x)) { *bad = 1; break; }
        if (n == cap) { cap *= 2; v = bb_realloc(v, cap, sizeof(uint64_t)); }
        v[n++] = x;
    }
    *out = v; return n;
}
static size_t parse_mc_list(const char* line, MC** out, int* bad) {
    size_t n = 0, cap = 256; MC* v = bb_malloc(cap, sizeof(MC));
    const char* p = line + 1;
    while (*p) {
        uint64_t qs, L, R;
        if (*p++ != '\t' || !read_hex(&p, &qs) || qs > UINT32_MAX ||
            *p++ != ':' || !read_hex(&p, &L) || *p++ != ':' || !read_hex(&p, &R)) {
            *bad = 1; break;
        }
        if (n == cap) { cap *= 2; v = bb_realloc(v, cap, sizeof(MC)); }
        v[n].qs = (uint32_t)qs; v[n].L = L; v[n].R = R; n++;
    }
    *out = v; return n;
}

static int in_u64(const uint64_t* v, size_t n, uint64_t x) { return bsearch(&x, v, n, sizeof(uint64_t), cmp_u64) != NULL; }
static int in_mc(const MC* v, size_t n, uint32_t qs, uint64_t L, uint64_t R) {
    MC k; k.qs = qs; k.L = L; k.R = R; return bsearch(&k, v, n, sizeof(MC), cmp_mc) != NULL;
}
static size_t lower_kx(const KX* v, size_t n, uint64_t key) {
    size_t lo = 0, hi = n;
    while (lo < hi) { size_t mid = (lo + hi) / 2; if (v[mid].key < key) lo = mid + 1; else hi = mid; }
    return lo;
}

/* n-grams carry (position of their head-nearest cell) mod B in bits 60..63; a local configuration carries
 * (head position) mod B in bits 20.. of its first field (bits 0..2 state, bits 3..19 symbol under the head).
 * The symbol field is 17 bits wide, so an augmented symbol (1 + 4k bits) fits only for history length k <= 4.
 * A longer history would spill into the phase field, where "oldest visit" and "head position" become
 * indistinguishable and the closure check no longer follows the machine: such certificates are refused. */
#define MAX_HISTORY 4
#define PHASE_OF(g) ((int)((g) >> 60))
#define PHASE_BITS (0xFULL << 60)
static int check_ngram(const Machine* m, int st, int n, int k, int B, char* lL, char* lR, char* lM, int64_t left, int64_t right, int64_t middle) {
    if (n < 1 || n > 60 || k < 0 || k > MAX_HISTORY) return 0;
    int bits = 1 + 4 * k;
    if (n * bits > 60 || m->nstates > 8 || B < 1 || B > 15 || (B > 1 && n * bits > 56)) return 0;
    uint64_t gmask = (1ULL << (n * bits)) - 1, symmask = (1ULL << bits) - 1;
    int keybits = (n - 1) * bits; uint64_t keymask = (1ULL << keybits) - 1;
    uint32_t histmask = k ? (uint32_t)((1ULL << (4 * k)) - 1) : 0;
    uint64_t *Ls, *Rs; MC* Ms; int bad = 0;
    size_t nL = parse_u64_list(lL, &Ls, &bad), nR = parse_u64_list(lR, &Rs, &bad);
    size_t nM = parse_mc_list(lM, &Ms, &bad);
    int ok = !bad && nL == (size_t)left && nR == (size_t)right && nM == (size_t)middle;
    KX* idx[2] = {NULL, NULL};
    if (ok) {
        qsort(Ls, nL, sizeof(uint64_t), cmp_u64); qsort(Rs, nR, sizeof(uint64_t), cmp_u64); qsort(Ms, nM, sizeof(MC), cmp_mc);
        for (size_t i = 1; i < nL && ok; i++) if (Ls[i] == Ls[i-1]) ok = 0;
        for (size_t i = 1; i < nR && ok; i++) if (Rs[i] == Rs[i-1]) ok = 0;
        for (size_t i = 1; i < nM && ok; i++) if (!cmp_mc(&Ms[i-1], &Ms[i])) ok = 0;
        for (size_t i = 0; i < nL && ok; i++) if ((Ls[i] & ~(gmask | PHASE_BITS)) || PHASE_OF(Ls[i]) >= B) ok = 0;
        for (size_t i = 0; i < nR && ok; i++) if ((Rs[i] & ~(gmask | PHASE_BITS)) || PHASE_OF(Rs[i]) >= B) ok = 0;
        /* the all-blank n-gram at every phase on both sides, and the initial local configuration (phase 0) */
        for (int ph = 0; ph < B && ok; ph++)
            if (!in_u64(Ls, nL, (uint64_t)ph << 60) || !in_u64(Rs, nR, (uint64_t)ph << 60)) ok = 0;
        if (!in_mc(Ms, nM, (uint32_t)st, 0, 0)) ok = 0;
    }
    if (ok) {
        for (int z = 0; z < 2; z++) {
            const uint64_t* v = z ? Rs : Ls; size_t cnt = z ? nR : nL;
            idx[z] = bb_malloc((cnt + 1), sizeof(KX));
            for (size_t i = 0; i < cnt; i++) { idx[z][i].key = (v[i] & keymask) | (v[i] & PHASE_BITS); idx[z][i].x = (v[i] & gmask) >> keybits; }
            qsort(idx[z], cnt, sizeof(KX), cmp_kx);
        }
        for (size_t i = 0; i < nM && ok; i++) {
            uint32_t qs = Ms[i].qs; int q = qs & 7; uint64_t sym = (qs >> 3) & 0x1FFFF; int ph = (int)(qs >> 20); int bit = (int)(sym & 1);
            if (q >= m->nstates || (sym & ~symmask) || ph >= B || (Ms[i].L & ~gmask) || (Ms[i].R & ~gmask)) { ok = 0; break; }
            int nq = m->nx[q][bit];
            if (nq < 0) { ok = 0; break; }                       /* a halting transition is enabled */
            uint64_t hist = ((((sym >> 1) << 4) | (uint64_t)(1 + 2 * q + bit)) & histmask);
            uint64_t wsym = (uint64_t)m->wr[q][bit] | (hist << 1);
            int right = m->mv[q][bit] > 0;
            uint64_t stay = right ? Ms[i].L : Ms[i].R, go = right ? Ms[i].R : Ms[i].L;
            uint64_t pushed = ((stay << bits) | wsym) & gmask;   /* new nearest n-gram on the side left behind */
            if (!in_u64(right ? Ls : Rs, right ? nL : nR, pushed | ((uint64_t)ph << 60))) { ok = 0; break; }
            int nph = right ? (ph + 1) % B : (ph + B - 1) % B;   /* new head phase */
            int eph = right ? (ph + 2) % B : (ph + 2 * B - 2) % B; /* phase of nearest cell of the extended n-gram */
            uint64_t newsym = go & symmask, key = go >> bits, tkey = key | ((uint64_t)eph << 60);
            const KX* ix = idx[right ? 1 : 0]; size_t cnt = right ? nR : nL;
            for (size_t j = lower_kx(ix, cnt, tkey); j < cnt && ix[j].key == tkey; j++) {
                uint64_t ext = (ix[j].x << keybits) | key;
                uint32_t nqs = (uint32_t)nq | (uint32_t)(newsym << 3) | ((uint32_t)nph << 20);
                int present = right ? in_mc(Ms, nM, nqs, pushed, ext) : in_mc(Ms, nM, nqs, ext, pushed);
                if (!present) { ok = 0; break; }
            }
        }
    }
    free(Ls); free(Rs); free(Ms); free(idx[0]); free(idx[1]);
    return ok;
}

/* ---- Repeated Word List closure check ----
 * config text:  <state><dir>|<left stack>|<right stack>    dir '>' = about to enter the right stack's top block
 * stack text:   word:count,word:count,...  nearest block first; word = `len` cells in tape order; count = k or '+'
 * '+' means "at least T blocks"; below each stack the tape is blank forever.
 */
#define WMAX 96
typedef struct { char w[28]; int64_t c; } WItem;                 /* c = -1 for '+' */
typedef struct { int q, dir, n[2]; WItem s[2][WMAX]; } WCfg;  /* s[0] left, s[1] right */
static int cmp_str(const void* a, const void* b) { return strcmp(*(char* const*)a, *(char* const*)b); }

static int w_parse(const char* t, int len, int nstates, WCfg* c) {
    if (t[0] < 'A' || t[0] >= 'A' + nstates || (t[1] != '<' && t[1] != '>') || t[2] != '|') return 0;
    c->q = t[0] - 'A'; c->dir = (t[1] == '>'); c->n[0] = c->n[1] = 0;
    const char* p = t + 3;
    for (int z = 0; z < 2; z++) {
        while (*p && *p != '|') {
            if (c->n[z] >= WMAX) return 0;
            WItem* it = &c->s[z][c->n[z]];
            for (int j = 0; j < len; j++) { if (p[j] != '0' && p[j] != '1') return 0; it->w[j] = p[j]; }
            it->w[len] = 0; p += len;
            if (*p != ':') return 0;
            p++;
            if (*p == '+') { it->c = -1; p++; }
            else {
                int64_t v = 0;
                while (*p >= '0' && *p <= '9') {
                    if (v > (INT64_MAX - (*p - '0')) / 10) return 0;
                    v = 10 * v + (*p++ - '0');
                }
                if (v == 0) return 0;
                it->c = v;
            }
            c->n[z]++;
            if (*p && *p != '|') {
                if (*p++ != ',' || !*p || *p == '|') return 0;
            }
        }
        if (z == 0) { if (*p != '|') return 0; p++; }
    }
    return *p == 0;
}
static void w_print(const WCfg* c, int len, char* out) {
    char* o = out;
    *o++ = (char)('A' + c->q); *o++ = c->dir ? '>' : '<';
    for (int z = 0; z < 2; z++) {
        *o++ = '|';
        for (int i = 0; i < c->n[z]; i++) {
            if (i) *o++ = ',';
            const WItem* item = &c->s[z][i];
            memcpy(o, item->w, (size_t)len); o += len;
            *o++ = ':';
            if (item->c < 0) *o++ = '+';
            else if (item->c < 10) *o++ = (char)('0' + item->c);
            else o += sprintf(o, "%" PRId64, item->c);
        }
    }
    *o = 0;
}
static int w_push(WCfg* c, int z, const char* w, int len, int64_t T) {
    int blank = 1;
    for (int j = 0; j < len; j++) if (w[j] != '0') blank = 0;
    if (c->n[z] > 0 && strcmp(c->s[z][0].w, w) == 0) {
        int64_t count = c->s[z][0].c;
        if (count >= 0) c->s[z][0].c = count >= T - 1 ? -1 : count + 1;
        return 1;
    }
    if (c->n[z] == 0 && blank) return 1;
    if (c->n[z] >= WMAX) return 0;
    memmove(&c->s[z][1], &c->s[z][0], sizeof(WItem) * (size_t)c->n[z]);
    strcpy(c->s[z][0].w, w); c->s[z][0].c = (1 >= T) ? -1 : 1; c->n[z]++;
    return 1;
}
static int check_repwl(const Machine* m, int st, int len, int64_t T, char* line, int64_t expected) {
    if (len < 1 || len > 24 || T < 1 || line[0] != 'W') return 0;
    size_t n = 0, cap = 1024; char** cf = bb_malloc(cap, sizeof(char*));
    for (char* p = line + 1; *p == '\t'; ) {
        *p++ = 0;
        if (n == cap) { cap *= 2; cf = bb_realloc(cf, cap, sizeof(char*)); }
        cf[n++] = p;
        while (*p && *p != '\t') p++;
    }
    qsort(cf, n, sizeof(char*), cmp_str);
    int ok = n == (size_t)expected;
    for (size_t i = 1; i < n && ok; i++) if (!strcmp(cf[i-1], cf[i])) ok = 0;
    char init[8]; sprintf(init, "%c>||", 'A' + st);
    { char* k = init; if (!bsearch(&k, cf, n, sizeof(char*), cmp_str)) ok = 0; }
    WCfg* c = bb_malloc(1, sizeof(WCfg)); WCfg* branch = bb_malloc(1, sizeof(WCfg));
    char* buf = bb_malloc(2 * WMAX * 48 + 64, 1);
    uint64_t bound = (uint64_t)m->nstates * len * (1ULL << len) + 1;
    for (size_t i = 0; i < n && ok; i++) {
        if (!w_parse(cf[i], len, m->nstates, c)) { ok = 0; break; }
        int z = c->dir ? 1 : 0;                       /* stack the head is about to enter */
        int nopt = (c->n[z] > 0 && c->s[z][0].c < 0) ? 2 : 1;
        for (int o = 0; o < nopt && ok; o++) {
            /* Consume the parsed configuration in place on the last branch.
             * Only a '+' requires a second copy, and only its live items matter. */
            WCfg* d = c;
            if (o + 1 < nopt) {
                d = branch; d->q = c->q; d->dir = c->dir;
                for (int side = 0; side < 2; side++) {
                    d->n[side] = c->n[side];
                    memcpy(d->s[side], c->s[side], (size_t)c->n[side] * sizeof(WItem));
                }
            }
            char blk[28];
            if (d->n[z] == 0) { memset(blk, '0', (size_t)len); blk[len] = 0; }
            else {
                strcpy(blk, d->s[z][0].w);
                int64_t rem = (d->s[z][0].c < 0) ? (o == 0 ? -1 : T - 1) : d->s[z][0].c - 1;
                if (rem == 0) { memmove(&d->s[z][0], &d->s[z][1], sizeof(WItem) * (size_t)(d->n[z] - 1)); d->n[z]--; }
                else d->s[z][0].c = rem;
            }
            int q = d->q, pos = d->dir ? 0 : len - 1, outcome = 2;   /* 0 exit, 1 halt, 2 runs forever inside block */
            /* A short internal cycle can otherwise take billions of
             * iterations to certify. Compare against one exact checkpoint
             * with a doubling interval, keeping short block exits cheap. */
            char saved[28];
            int saved_q = -1, saved_pos = -1;
            uint64_t checkpoint = 64;
            for (uint64_t t = 0; t < bound; t++) {
                if (t >= 64) {
                    if (q == saved_q && pos == saved_pos && !memcmp(blk, saved, (size_t)len)) break;
                    if (t == checkpoint) {
                        saved_q = q; saved_pos = pos;
                        memcpy(saved, blk, (size_t)len);
                        checkpoint *= 2;
                    }
                }
                int b = blk[pos] - '0';
                blk[pos] = (char)('0' + m->wr[q][b]);
                pos += m->mv[q][b];
                int nq = m->nx[q][b];
                if (nq < 0) { outcome = 1; break; }
                q = nq;
                if (pos < 0 || pos >= len) { outcome = 0; break; }
            }
            if (outcome == 1) { ok = 0; break; }
            if (outcome == 2) continue;
            int exr = pos >= len;                       /* exits to the right: block joins the left stack */
            if (!w_push(d, exr ? 0 : 1, blk, len, T)) { ok = 0; break; }
            d->q = q; d->dir = exr;
            w_print(d, len, buf);
            char* k = buf;
            if (!bsearch(&k, cf, n, sizeof(char*), cmp_str)) ok = 0;
        }
    }
    free(c); free(branch); free(buf); free(cf);
    return ok;
}


/* ---- FAR (finite automata reduction) certificate check ----
 * DFA delta over N states reads the half-tape behind the head (orientation 'L': cells left of the head, far end
 * first; 'R': mirror image); NFA states q*Q+f and sink N*Q; rows T0[x], T1[x] and accept set are bit masks.
 * Conditions (see docs/deciders.md): delta(0,0)=0; sink absorbing and accepting; accept == pre_0(accept) on all states;
 * halting transitions lead to sink; the two predecessor inclusions; (0,start) not accepting.
 */
static int check_far(const Machine* m0, int st, char orient, int N, char* line) {
    Machine m = *m0; int Q = m.nstates;
    /* N <= 10: the DFA table is written with one decimal digit per entry and stored in delta[10][2] */
    if ((orient != 'L' && orient != 'R') || N < 1 || N > 10 || N * Q + 1 > 64 || line[0] != 'F' || line[1] != '\t') return 0;
    if (orient == 'R') for (int q = 0; q < Q; q++) for (int b = 0; b < 2; b++) m.mv[q][b] = -m.mv[q][b];
    int S = N * Q + 1, sink = N * Q, delta[10][2];
    const char* p = line + 2;
    for (int i = 0; i < 2 * N; i++) { if (p[i] < '0' || p[i] >= '0' + N) return 0; delta[i / 2][i % 2] = p[i] - '0'; }
    p += 2 * N;
    uint64_t T[2][64], acc, full = (S == 64) ? ~0ULL : ((1ULL << S) - 1);
    for (int b = 0; b < 2; b++) {
        if (*p != '\t') return 0;
        p++;
        for (int x = 0; x < S; x++) {
            if (!read_hex(&p, &T[b][x]) || (T[b][x] & ~full)) return 0;
            if (x + 1 < S) { if (*p != ',') return 0; p++; }
        }
    }
    if (*p++ != '\t' || !read_hex(&p, &acc) || *p || (acc & ~full)) return 0;
    if (delta[0][0] != 0) return 0;
    if (!(acc >> sink & 1) || !(T[0][sink] >> sink & 1) || !(T[1][sink] >> sink & 1)) return 0;
    for (int x = 0; x < S; x++) if (((T[0][x] & acc) != 0) != (int)(acc >> x & 1)) return 0;
    for (int f = 0; f < Q; f++) for (int r = 0; r < 2; r++) {
        int w = m.wr[f][r], t = m.nx[f][r];
        for (int q = 0; q < N; q++) {
            if (t < 0) { if (!(T[r][q * Q + f] >> sink & 1)) return 0; }
            else if (m.mv[f][r] > 0) { if (!(T[r][q * Q + f] >> (delta[q][w] * Q + t) & 1)) return 0; }
            else for (int b = 0; b < 2; b++) {
                uint64_t mid = T[b][q * Q + t], img = 0;
                for (int y = 0; y < S; y++) if (mid >> y & 1) img |= T[w][y];
                if (img & ~T[r][delta[q][b] * Q + f]) return 0;
            }
        }
    }
    return !(acc >> st & 1);
}

/* Fields of a verdict line.  A number is a plain decimal (digits only: no sign, no blanks, no leading zero, no
 * trailing text) that fits a signed 64-bit integer.  The line is echoed verbatim on acceptance,
 * so what is echoed must be exactly what was checked. */
static int field_num(const char** pp, int64_t* out) {
    const char* p = *pp;
    if (*p != '\t') return 0;
    p++;
    if (*p < '0' || *p > '9' || (*p == '0' && p[1] >= '0' && p[1] <= '9')) return 0;
    int64_t v = 0;
    for (; *p >= '0' && *p <= '9'; p++) {
        if (v > (INT64_MAX - (*p - '0')) / 10) return 0;
        v = v * 10 + (*p - '0');
    }
    if (*p && *p != '\t') return 0;
    *pp = p; *out = v;
    return 1;
}
static int field_char(const char** pp, char* out) {
    const char* p = *pp;
    if (p[0] != '\t' || !p[1] || (p[2] && p[2] != '\t')) return 0;
    *out = p[1]; *pp = p + 2;
    return 1;
}
static int in_range(int64_t v, int64_t lo, int64_t hi) { return v >= lo && v <= hi; }

/* One line of push-back: a certificate body that is cut short must not swallow the verdict line after it. */
static char* pend_buf = NULL; static size_t pend_cap = 0, pend_len = 0;
static size_t get_line(char** buf, size_t* cap) {
    if (pend_len) {
        size_t len = pend_len; pend_len = 0;
        char* t = *buf; size_t tc = *cap;
        *buf = pend_buf; *cap = pend_cap; pend_buf = t; pend_cap = tc;
        return len;
    }
#ifdef _WIN32
    /* Count bytes even past an embedded NUL. MinGW lacks getline. */
    size_t len = 0;
    int ch;
    while ((ch = getc(stdin)) != EOF) {
        if (len + 1 >= *cap) {
            *cap = *cap ? bb_bytes(*cap, 2) : 4096;
            *buf = bb_realloc(*buf, *cap, 1);
        }
        (*buf)[len++] = (char)ch;
        if (ch == '\n') break;
    }
    if (ferror(stdin)) { perror("certificate input"); exit(2); }
    if (!len) return 0;
    (*buf)[len] = 0;
#else
    ssize_t n = getline(buf, cap, stdin);
    if (n < 0 && feof(stdin)) return 0;
    if (n < 0 || ferror(stdin)) { perror("certificate input"); exit(2); }
    size_t len = (size_t)n;
#endif
    if (len >= 2 && (*buf)[len - 2] == '\r' && (*buf)[len - 1] == '\n') {
        (*buf)[len - 2] = '\n';
        (*buf)[--len] = 0;
    }
    return len;
}
/* read one certificate body line that must start with `tag`; any other line is pushed back and the body is incomplete */
static int read_body(char** buf, size_t* cap, char tag) {
    size_t len = get_line(buf, cap);
    if (!len) return 0;
    if ((*buf)[0] != tag) {
        char* t = pend_buf; size_t tc = pend_cap;
        pend_buf = *buf; pend_cap = *cap; *buf = t; *cap = tc; pend_len = len;
        return 0;
    }
    if ((*buf)[len - 1] == '\n') (*buf)[--len] = 0;
    return memchr(*buf, 0, len) == NULL;
}

/* Error text can itself contain record separators understood by consumers
 * such as splitlines(). Only an LF-framed reader may request raw diagnostics. */
static void error_text(const char* line, size_t len, int raw) {
    if (raw) { fwrite(line, 1, len, stdout); return; }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)line[i];
        if (c == '\t' || c == '\n' || (c >= ' ' && c <= '~')) putchar(c);
        else printf("\\x%02x", (unsigned)c);
    }
}

int main(int argc, char** argv) {
#ifdef _WIN32
    /* Preserve ASCII SUB in claims and the exact bytes of raw diagnostics. */
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || _setmode(_fileno(stdout), _O_BINARY) < 0) return 2;
#endif
    int raw_errors = argc == 2 && !strcmp(argv[1], "--raw-errors");
    char *line = NULL, *l1 = NULL, *l2 = NULL, *l3 = NULL; size_t cap = 0, c1 = 0, c2 = 0, c3 = 0;
    int64_t nok = 0, nfail = 0, nunk = 0;
    size_t len;
    while ((len = get_line(&line, &cap)) > 0) {
        if (line[0] != 'V') { if (line[0] == 'E') { error_text(line, len, raw_errors); nfail++; } continue; }
        if (line[len - 1] == '\n') line[--len] = 0;
        /* Check the whole record before using C string operations. In particular,
         * an embedded NUL must never shorten a claim to a valid prefix. */
        size_t i = 0;
        while (i < len && (line[i] == '\t' || (line[i] >= ' ' && line[i] <= '~'))) i++;
        if (i != len) {
            fputs("FAIL\tparse\t", stdout);
            error_text(line, len, raw_errors);
            putchar('\n'); nfail++; continue;
        }
        char tbl[80], verdict[16], stc; int64_t a = 0, b = 0, c = 0, d = 0, e = 0; char side = '?';
        /* exactly:  V <tab> table <tab> one start letter <tab> verdict [<tab> arguments]  */
        const char* args = NULL;
        {
            const char* f1 = line + 2; const char* t1 = line[1] == '\t' ? strchr(f1, '\t') : NULL;
            size_t tl = t1 ? (size_t)(t1 - f1) : 0;
            if (tl >= 1 && tl <= 79 && t1[1] && t1[1] != '\t' && t1[2] == '\t') {
                const char* f3 = t1 + 3; size_t vl = strcspn(f3, "\t");
                if (vl >= 1 && vl <= 15) {
                    memcpy(tbl, f1, tl); tbl[tl] = 0; stc = t1[1]; memcpy(verdict, f3, vl); verdict[vl] = 0;
                    args = f3 + vl;
                }
            }
        }
        if (!args) { printf("FAIL\tparse\t%s\n", line); nfail++; continue; }
        Machine m; int st = stc - 'A', ok = 0, unk = 0;
        const char* rest = line + 2;
        if (!load_machine(tbl, &m) || st < 0 || st >= m.nstates) { printf("FAIL\t%s\n", rest); nfail++; continue; }
        /* every verdict has a fixed list of arguments; a line with missing, malformed or extra ones is refused */
        if (!strcmp(verdict, "HALT")) { if (field_num(&args, &a) && field_num(&args, &b) && !*args) ok = check_halt(&m, st, a, b); }
        else if (!strcmp(verdict, "NH_GRAPH")) { if (!*args) ok = check_graph(&m, st); }
        else if (!strcmp(verdict, "NH_CYCLER")) { if (field_num(&args, &a) && field_num(&args, &b) && !*args) ok = check_cycler(&m, st, a, b); }
        else if (!strcmp(verdict, "NH_TC")) { if (field_char(&args, &side) && field_num(&args, &a) && field_num(&args, &b) && !*args) ok = check_tc(&m, st, side, a, b); }
        else if (!strcmp(verdict, "NH_NGRAM")) {
            int64_t B = 1;
            int good = field_num(&args, &a) && field_num(&args, &b) && field_num(&args, &c) && field_num(&args, &d) && field_num(&args, &e);
            if (good && *args == '\t') good = field_num(&args, &B);           /* optional sixth field: position modulus */
            good = good && !*args && in_range(a, 1, 60) && in_range(b, 0, MAX_HISTORY) && in_range(B, 1, 15);
            /* the body lines are read whenever the verdict is NH_NGRAM, so that a refused header cannot leave them
             * in the stream; they are checked only under a well-formed header */
            int body = read_body(&l1, &c1, 'L') && read_body(&l2, &c2, 'R') && read_body(&l3, &c3, 'M');
            if (good && body) ok = check_ngram(&m, st, (int)a, (int)b, (int)B, l1, l2, l3, c, d, e);
        }
        else if (!strcmp(verdict, "NH_REPWL")) {
            int good = field_num(&args, &a) && field_num(&args, &b) && field_num(&args, &c) && !*args && in_range(a, 1, 24);
            int body = read_body(&l1, &c1, 'W');
            if (good && body) ok = check_repwl(&m, st, (int)a, b, l1, c);
        }
        else if (!strcmp(verdict, "NH_FAR")) {
            int good = field_char(&args, &side) && field_num(&args, &a) && !*args && in_range(a, 1, 10);
            int body = read_body(&l1, &c1, 'F');
            if (good && body) ok = check_far(&m, st, side, (int)a, l1);
        }
        else if (!strcmp(verdict, "UNKNOWN")) unk = 1;
        if (unk) { printf("UNK\t%s\n", rest); nunk++; }
        else if (ok) { printf("OK\t%s\n", rest); nok++; }
        else { printf("FAIL\t%s\n", rest); nfail++; }
    }
    fprintf(stderr, "nh_certcheck: OK=%" PRId64 " FAIL=%" PRId64 " UNK=%" PRId64 "\n", nok, nfail, nunk);
    return nfail ? 1 : 0;
}
