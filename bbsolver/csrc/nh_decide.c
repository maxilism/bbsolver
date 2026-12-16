/*
 * nh_decide.c -- standalone blank-tape halting / non-halting decider for 2-symbol TMs (<= 8 states).
 *
 * For every input line "TABLE [START]" (START = state letter, or '*' / absent = all states) it emits
 * one verdict per (table, start) and, with -c, a certificate that the independent checkers
 * (nh_certcheck.c and bbsolver/nhcheck.py) re-verify from scratch.
 *
 * Verdicts (all refer to the BLANK two-way infinite tape, start state START):
 *   HALT       steps ones          direct simulation halted (halting transition counts as a step)
 *   NH_GRAPH                       no halting transition reachable in the state graph from START
 *   NH_CYCLER  t0 t1               configuration at t1 equals configuration at t0 (exact repeat)
 *   NH_TC      side t0 t1          translated cycler: record-breaking configurations at t0 < t1 on the same
 *                                  side, same state, and identical tape on the whole window the head touched
 *   NH_NGRAM   n k nL nR nM B      n-gram Closed Position Set with history-k augmented symbols and
 *                                  position-mod-B tags (B = 1: plain)
 *   NH_REPWL   len T nodes         Repeated-Word-List closure: tape cut into blocks of `len` cells, run-length
 *                                  encoded, run lengths >= T abstracted to "+"
 *   UNKNOWN    T span ones         nothing above applied ("did not halt within T" -- NOT a proof)
 *
 * Soundness arguments are documented in docs/deciders.md.
 *
 * Build: gcc -O2 -fopenmp -o nh_decide nh_decide.c      (without OpenMP it builds single-threaded)
 * Usage: nh_decide [-T simsteps] [-t threads] [-c] [-W] [-g "n,k,cap[,B];..."] [-w "len,T,cap;..."] < tables.txt
 *        (-G = skip graph reachability, -W = try the RepWL configurations before the n-gram ones; -g "" / -w "" disable a stage;
 *         -S cells = bound the simulated tape to +-cells around the start; a run that leaves it is reported
 *         UNKNOWN with the step count it reached)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAXQ 8
typedef struct { int8_t w[MAXQ][2], d[MAXQ][2], ns[MAXQ][2]; int Q; uint8_t read[MAXQ][2]; } TM;

/* One recent result per worker and start state. Reuse is possible only
 * if all rules inspected by simulation AND proof search still agree. */
typedef struct {
    TM table;
    size_t size;
    char body[8192];
} Recent;

/* Z or '-' in the next-state column = halt.  State letters A..H are real states. */
static int parse_tm(const char* s, TM* tm) {
    int q = 0; const char* p = s;
    while (*p && *p != '\t' && *p != ' ' && *p != '\n') {
        if (*p == '_') { p++; continue; }
        if (q >= MAXQ) return -1;
        for (int b = 0; b < 2; b++) {
            if (!p[0] || !p[1] || !p[2]) return -1;
            if (p[0] == '-' ) { tm->w[q][b] = 1; tm->d[q][b] = 1; tm->ns[q][b] = -1; }
            else {
                if (p[0] != '0' && p[0] != '1') return -1;
                if (p[1] != 'L' && p[1] != 'R') return -1;
                tm->w[q][b] = (int8_t)(p[0] - '0');
                tm->d[q][b] = (p[1] == 'R') ? 1 : -1;
                if (p[2] == 'Z' || p[2] == '-') tm->ns[q][b] = -1;
                else if (p[2] >= 'A' && p[2] <= 'H') tm->ns[q][b] = (int8_t)(p[2] - 'A');
                else return -1;
            }
            p += 3;
        }
        q++;
    }
    tm->Q = q;
    for (int i = 0; i < q; i++) for (int b = 0; b < 2; b++) if (tm->ns[i][b] >= q) return -1;
    return q;
}

enum { V_UNKNOWN = 0, V_HALT, V_GRAPH, V_CYCLER, V_TC, V_NGRAM };
typedef struct {
    int verdict;
    int64_t steps; int ones, span;
    int64_t t0, t1; int side;
    int n, k, nL, nR, nM;
} Res;

/* ------------------------------------------------------------------ simulation phase */
typedef struct {
    int64_t T;
    uint8_t *tape, *snapL, *snapR, *snapC;
    int sLmn, sLmx, sRmn, sRmx, sCmn, sCmx;
    Recent recent[MAXQ];
} SimW;

static uint64_t *ZOB;
static uint64_t splitmix(uint64_t* x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int64_t SPANLIM = 0;   /* -S: max head excursion from the start cell (0 = T, i.e. unbounded within T) */
static int64_t tape_half(int64_t T) { return (SPANLIM > 0 && SPANLIM < T) ? SPANLIM : T; }
static void simw_init(SimW* w, int64_t T) {
    size_t sz = (size_t)(2 * tape_half(T) + 32);
    w->T = T;
    w->tape = calloc(sz, 1); w->snapL = calloc(sz, 1); w->snapR = calloc(sz, 1); w->snapC = calloc(sz, 1);
    if (!w->tape || !w->snapL || !w->snapR || !w->snapC) {
        fprintf(stderr, "cannot allocate simulator tapes\n");
        exit(2);
    }
    w->sLmn = w->sRmn = w->sCmn = 1; w->sLmx = w->sRmx = w->sCmx = 0;
}

static void sim_phase(TM* tm, int st, SimW* W, Res* r) {
    const int64_t T = W->T;
    const int C = (int)(tape_half(T) + 16);
    const int HLO = 8, HHI = 2 * C - 8;        /* stop (UNKNOWN) if the head leaves [HLO, HHI]; only possible with -S */
    uint8_t* tape = W->tape;
    int h = C, mn = C, mx = C, s = st, ones = 0;
    uint64_t hash = 0;
    /* translated-cycler Brent state */
    int Lvalid = 0, Lstate = 0, Lpos = 0; int64_t Ltime = 0, Lcount = 0, Lpower = 1; int hiSinceL = C;
    int Rvalid = 0, Rstate = 0, Rpos = 0; int64_t Rtime = 0, Rcount = 0, Rpower = 1; int loSinceR = C;
    /* cycler Brent state */
    uint64_t Chash = 0, Cnext = 1; int Cstate = -1, Cpos = 0; int64_t Ctime = 0;
    r->verdict = V_UNKNOWN;

    /* At the last checkpoint Cnext can double to 2^63. The loop's
       final increment also needs one bit more than a signed budget. */
    for (uint64_t t = 1; t <= (uint64_t)T; t++) {
        int sym = tape[h];
        tm->read[s][sym] = 1;
        int nw = tm->w[s][sym], ns = tm->ns[s][sym];
        if (nw != sym) { tape[h] = (uint8_t)nw; ones += nw ? 1 : -1; hash ^= ZOB[h]; }
        h += tm->d[s][sym];
        if (ns < 0) {
            r->verdict = V_HALT; r->steps = t; r->ones = ones;
            if (h < mn) mn = h;
            if (h > mx) mx = h;
            r->span = mx - mn + 1;
            goto done;
        }
        s = ns;
        if (h > hiSinceL) hiSinceL = h;
        if (h < loSinceR) loSinceR = h;
        if (h < mn) {
            mn = h;
            if (h <= HLO) { r->steps = t; r->ones = ones; r->span = mx - mn + 1; goto done; }
            if (Lvalid && Lstate == s) {
                int D = hiSinceL - Lpos;
                if (memcmp(tape + h, W->snapL + Lpos, (size_t)D + 1) == 0) {
                    r->verdict = V_TC; r->side = 0; r->t0 = Ltime; r->t1 = t; goto done;
                }
            }
            if (++Lcount >= Lpower) {
                if (W->sLmx >= W->sLmn) memset(W->snapL + W->sLmn, 0, (size_t)(W->sLmx - W->sLmn + 1));
                memcpy(W->snapL + mn, tape + mn, (size_t)(mx - mn + 1));
                W->sLmn = mn; W->sLmx = mx;
                Lvalid = 1; Lstate = s; Lpos = h; Ltime = t; Lcount = 0; Lpower *= 2; hiSinceL = h;
            }
        } else if (h > mx) {
            mx = h;
            if (h >= HHI) { r->steps = t; r->ones = ones; r->span = mx - mn + 1; goto done; }
            if (Rvalid && Rstate == s) {
                int D = Rpos - loSinceR;
                if (memcmp(tape + h - D, W->snapR + Rpos - D, (size_t)D + 1) == 0) {
                    r->verdict = V_TC; r->side = 1; r->t0 = Rtime; r->t1 = t; goto done;
                }
            }
            if (++Rcount >= Rpower) {
                if (W->sRmx >= W->sRmn) memset(W->snapR + W->sRmn, 0, (size_t)(W->sRmx - W->sRmn + 1));
                memcpy(W->snapR + mn, tape + mn, (size_t)(mx - mn + 1));
                W->sRmn = mn; W->sRmx = mx;
                Rvalid = 1; Rstate = s; Rpos = h; Rtime = t; Rcount = 0; Rpower *= 2; loSinceR = h;
            }
        }
        if (hash == Chash && s == Cstate && h == Cpos) {
            int lo = mn < W->sCmn ? mn : W->sCmn, hi = mx > W->sCmx ? mx : W->sCmx;
            if (memcmp(tape + lo, W->snapC + lo, (size_t)(hi - lo + 1)) == 0) {
                r->verdict = V_CYCLER; r->t0 = Ctime; r->t1 = t; goto done;
            }
        }
        if (t == Cnext) {
            if (W->sCmx >= W->sCmn) memset(W->snapC + W->sCmn, 0, (size_t)(W->sCmx - W->sCmn + 1));
            memcpy(W->snapC + mn, tape + mn, (size_t)(mx - mn + 1));
            W->sCmn = mn; W->sCmx = mx;
            Chash = hash; Cstate = s; Cpos = h; Ctime = t; Cnext *= 2;
        }
    }
    r->steps = T; r->ones = ones; r->span = mx - mn + 1;
done:
    memset(tape + mn, 0, (size_t)(mx - mn + 1));
    if (W->sLmx >= W->sLmn) memset(W->snapL + W->sLmn, 0, (size_t)(W->sLmx - W->sLmn + 1));
    if (W->sRmx >= W->sRmn) memset(W->snapR + W->sRmn, 0, (size_t)(W->sRmx - W->sRmn + 1));
    if (W->sCmx >= W->sCmn) memset(W->snapC + W->sCmn, 0, (size_t)(W->sCmx - W->sCmn + 1));
    W->sLmn = W->sRmn = W->sCmn = 1; W->sLmx = W->sRmx = W->sCmx = 0;
}

static int graph_nonhalt(const TM* tm, int st) {
    int reach = 1 << st, changed = 1;
    while (changed) {
        changed = 0;
        for (int q = 0; q < tm->Q; q++) if (reach >> q & 1)
            for (int b = 0; b < 2; b++) {
                int ns = tm->ns[q][b];
                if (ns >= 0 && !(reach >> ns & 1)) { reach |= 1 << ns; changed = 1; }
            }
    }
    for (int q = 0; q < tm->Q; q++) if (reach >> q & 1)
        for (int b = 0; b < 2; b++) if (tm->ns[q][b] < 0) return 0;
    return 1;
}

/* ------------------------------------------------------------------ n-gram CPS with history-k symbols
 * symbol = bit | hist<<1, hist = last k (state,read-bit) visits of that cell, 4 bits each (0 = none).
 * Left n-gram packed with the cell NEAREST to the head in the low bits; same for the right n-gram.
 */
typedef struct { uint64_t L, R; uint32_t qs; } Mid;

typedef struct {
    uint64_t *g; int32_t *gnext; uint32_t *gslot; int ng, gcap;
    uint32_t *gh; uint32_t ghmask;
    uint64_t *kkey; int32_t *kx, *kw; uint32_t *kslot; int nk, kcap;
    uint32_t *kh; uint32_t khmask;
    int32_t *wmid, *wnext; int nw, wcap;
} Side;

typedef struct {
    Mid *mids; uint32_t *mslot; int nM, mcap;
    uint32_t *mh; uint32_t mhmask;
    Side S[2]; /* 0 = left, 1 = right */
    int b, n, B; uint64_t gmask, keymask; int keybits; uint32_t symmask, histmask;
    int overflow;
} NG;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
static uint32_t pow2ge(uint32_t x) { uint32_t p = 1; while (p < x) p <<= 1; return p; }

static void side_init(Side* S, int gcap, int mcap) {
    S->gcap = gcap; S->g = malloc(sizeof(uint64_t) * gcap); S->gnext = malloc(sizeof(int32_t) * gcap);
    S->gslot = malloc(sizeof(uint32_t) * gcap);
    S->ghmask = pow2ge(2 * gcap) - 1; S->gh = calloc(S->ghmask + 1, sizeof(uint32_t));
    S->kcap = gcap + mcap; S->kkey = malloc(sizeof(uint64_t) * S->kcap);
    S->kx = malloc(sizeof(int32_t) * S->kcap); S->kw = malloc(sizeof(int32_t) * S->kcap);
    S->kslot = malloc(sizeof(uint32_t) * S->kcap);
    S->khmask = pow2ge(2 * S->kcap) - 1; S->kh = calloc(S->khmask + 1, sizeof(uint32_t));
    S->wcap = mcap; S->wmid = malloc(sizeof(int32_t) * mcap); S->wnext = malloc(sizeof(int32_t) * mcap);
    S->ng = S->nk = S->nw = 0;
}
static void ng_init(NG* W, int mcap, int gcap) {
    W->mcap = mcap; W->mids = malloc(sizeof(Mid) * mcap); W->mslot = malloc(sizeof(uint32_t) * mcap);
    W->mhmask = pow2ge(2 * mcap) - 1; W->mh = calloc(W->mhmask + 1, sizeof(uint32_t));
    W->nM = 0;
    side_init(&W->S[0], gcap, mcap); side_init(&W->S[1], gcap, mcap);
}
static void ng_reset(NG* W) {
    for (int i = 0; i < W->nM; i++) W->mh[W->mslot[i]] = 0;
    W->nM = 0;
    for (int z = 0; z < 2; z++) {
        Side* S = &W->S[z];
        for (int i = 0; i < S->ng; i++) S->gh[S->gslot[i]] = 0;
        for (int i = 0; i < S->nk; i++) S->kh[S->kslot[i]] = 0;
        S->ng = S->nk = S->nw = 0;
    }
    W->overflow = 0;
}

static int side_node(Side* S, uint64_t key) {
    uint32_t i = (uint32_t)mix64(key ^ 0x1234567ULL) & S->khmask;
    while (S->kh[i]) {
        int id = (int)S->kh[i] - 1;
        if (S->kkey[id] == key) return id;
        i = (i + 1) & S->khmask;
    }
    if (S->nk >= S->kcap) return -1;
    int id = S->nk++;
    S->kkey[id] = key; S->kx[id] = -1; S->kw[id] = -1; S->kslot[id] = i; S->kh[i] = (uint32_t)id + 1;
    return id;
}

static int add_mid(NG* W, int q, uint32_t sym, uint64_t L, uint64_t R) {
    uint32_t qs = (uint32_t)q | (sym << 3);
    /* Keep R and qs separate: many distinct mids have the same R + qs.
       The hash only selects the first probe. Equality uses all three fields. */
    uint32_t i = (uint32_t)mix64(L * 0x9E3779B97F4A7C15ULL ^ R * 0xD6E8FEB86659FD93ULL ^ qs) & W->mhmask;
    while (W->mh[i]) {
        Mid* m = &W->mids[W->mh[i] - 1];
        if (m->L == L && m->R == R && m->qs == qs) return 0;
        i = (i + 1) & W->mhmask;
    }
    if (W->nM >= W->mcap) { W->overflow = 1; return 0; }
    int id = W->nM++;
    W->mids[id].L = L; W->mids[id].R = R; W->mids[id].qs = qs; W->mslot[id] = i; W->mh[i] = (uint32_t)id + 1;
    return 1;
}

#define PH_SHIFT 60
#define PH_MASK (0xFULL << PH_SHIFT)
/* With modulus B > 1 every n-gram is tagged (bits 60..63) with (position of its head-nearest cell) mod B and every
 * local configuration with (head position) mod B (bits 20.. of qs): n-gram CPS on a tape with static position tags.
 *
 * Layout of Mid.qs: bits 0..2 state, bits 3..19 symbol under the head, bits 20.. head phase.  The symbol field has
 * 17 bits and an augmented symbol has 1 + 4k, so the history length k must not exceed MAX_HISTORY = 4.  With k = 5
 * the oldest visit of the symbol lands in the phase field: emit_succ / ngram_cps then read it back as a phase, the
 * n-gram left behind is filed under a position tag that no lookup uses, the closure loses tape content and "closes"
 * for machines that halt.  Longer histories are refused instead of being computed wrongly. */
#define MAX_HISTORY 4
static void emit_succ(NG* W, TM* tm, int i, uint64_t x) {
    Mid c = W->mids[i];
    int q = c.qs & 7; uint32_t sym = (c.qs >> 3) & 0x1FFFFu; int ph = (int)(c.qs >> 20); int s = sym & 1;
    uint32_t nh = (((sym >> 1) << 4) | (uint32_t)(1 + 2 * q + s)) & W->histmask;
    tm->read[q][s] = 1;
    uint32_t wsym = (uint32_t)tm->w[q][s] | (nh << 1);
    int ns = tm->ns[q][s];
    uint64_t Ln, Rn; uint32_t s2; int ph2;
    if (tm->d[q][s] > 0) {
        Ln = ((c.L << W->b) | wsym) & W->gmask;
        s2 = (uint32_t)(c.R & W->symmask);
        Rn = (x << W->keybits) | (c.R >> W->b);
        ph2 = (ph + 1) % W->B;
    } else {
        Rn = ((c.R << W->b) | wsym) & W->gmask;
        s2 = (uint32_t)(c.L & W->symmask);
        Ln = (x << W->keybits) | (c.L >> W->b);
        ph2 = (ph + W->B - 1) % W->B;
    }
    add_mid(W, ns, s2 | ((uint32_t)ph2 << 17), Ln, Rn);
}

/* add (phase-tagged) n-gram G to side z; if new, wake every mid config waiting for an extension of its (n-1)-gram */
static void add_gram(NG* W, TM* tm, int z, uint64_t G) {
    Side* S = &W->S[z];
    uint32_t i = (uint32_t)mix64(G) & S->ghmask;
    while (S->gh[i]) {
        if (S->g[S->gh[i] - 1] == G) return;
        i = (i + 1) & S->ghmask;
    }
    if (S->ng >= S->gcap) { W->overflow = 1; return; }
    int id = S->ng++;
    S->g[id] = G; S->gslot[id] = i; S->gh[i] = (uint32_t)id + 1;
    int nd = side_node(S, (G & W->keymask) | (G & PH_MASK));
    if (nd < 0) { W->overflow = 1; return; }
    S->gnext[id] = S->kx[nd]; S->kx[nd] = id;
    uint64_t x = (G & W->gmask) >> W->keybits;
    for (int w = S->kw[nd]; w >= 0; w = S->wnext[w]) emit_succ(W, tm, S->wmid[w], x);
}

/* returns 1 = closed without halting (non-halting proved), 0 = abstract halt reached, -1 = cap overflow */
static int ngram_cps(TM* tm, int st, int n, int k, int B, NG* W) {
    ng_reset(W);
    W->n = n; W->b = 1 + 4 * k; W->B = B;
    if (k < 0 || k > MAX_HISTORY || n * W->b > 60 || n < 1 || B < 1 || B > 15 || (B > 1 && n * W->b > 56)) return -1;
    W->symmask = (1u << W->b) - 1; W->histmask = (k ? ((1u << (4 * k)) - 1) : 0);
    W->gmask = (1ULL << (n * W->b)) - 1;
    W->keybits = (n - 1) * W->b; W->keymask = (1ULL << W->keybits) - 1;
    for (int ph = 0; ph < B; ph++) { add_gram(W, tm, 0, (uint64_t)ph << PH_SHIFT); add_gram(W, tm, 1, (uint64_t)ph << PH_SHIFT); }
    add_mid(W, st, 0, 0, 0);
    for (int i = 0; i < W->nM; i++) {
        Mid c = W->mids[i];
        int q = c.qs & 7; uint32_t sym = (c.qs >> 3) & 0x1FFFFu; int ph = (int)(c.qs >> 20); int s = sym & 1;
        tm->read[q][s] = 1;
        if (tm->ns[q][s] < 0) return 0;
        uint32_t nh = (((sym >> 1) << 4) | (uint32_t)(1 + 2 * q + s)) & W->histmask;
        uint32_t wsym = (uint32_t)tm->w[q][s] | (nh << 1);
        int right = tm->d[q][s] > 0;
        int z = right ? 0 : 1;                        /* side that receives the written symbol */
        uint64_t near = z == 0 ? c.L : c.R, far = z == 0 ? c.R : c.L;
        add_gram(W, tm, z, (((near << W->b) | wsym) & W->gmask) | ((uint64_t)ph << PH_SHIFT));
        Side* S = &W->S[1 - z];                       /* side the head moves into */
        int phx = right ? (ph + 2) % B : (ph + 2 * B - 2) % B;   /* phase of the nearest cell of the extended n-gram */
        int nd = side_node(S, (far >> W->b) | ((uint64_t)phx << PH_SHIFT));
        if (nd < 0 || S->nw >= S->wcap) { W->overflow = 1; return -1; }
        int wi = S->nw++;
        S->wmid[wi] = i; S->wnext[wi] = S->kw[nd]; S->kw[nd] = wi;
        for (int e = S->kx[nd]; e >= 0; e = S->gnext[e]) emit_succ(W, tm, i, (S->g[e] & W->gmask) >> W->keybits);
        if (W->overflow) return -1;
    }
    return W->overflow ? -1 : 1;
}

/* ------------------------------------------------------------------ Repeated Word List (RepWL)
 * The tape is cut into blocks of `len` cells aligned at the start cell.  A configuration is
 *   (state q, direction dir, left stack, right stack)
 * with the head sitting on a block boundary and about to enter the top block of the stack it faces.
 * Stacks are run-length encoded lists of (word, count), count exact in 1..T-1 or PLUS (= any count >= T);
 * below the bottom of each stack lies the infinite blank tape (blank blocks are never stored at the bottom).
 */
#define RW_PLUS 0xFFFFu
#define RW_MAXD 40
typedef struct { uint32_t w; uint32_t c; } RItem;
typedef struct { int q, dir, nl, nr; RItem L[RW_MAXD + 2], R[RW_MAXD + 2]; } RCfg;   /* stacks top-first */
typedef struct {
    uint64_t* arena; size_t alen, acap;
    uint32_t* off; int nn, ncap;
    uint32_t* hs; uint32_t* hslot; uint32_t hmask;
    uint64_t* mk; uint32_t* mv; uint32_t* mtouched; int nmt; uint32_t mmask;
    int overflow;
} RW;

static void rw_init(RW* W, int ncap) {
    W->ncap = ncap; W->acap = (size_t)ncap * 12 + 1024; W->arena = malloc(W->acap * sizeof(uint64_t));
    W->off = malloc(sizeof(uint32_t) * (size_t)ncap); W->hslot = malloc(sizeof(uint32_t) * (size_t)ncap);
    W->hmask = pow2ge(2 * (uint32_t)ncap) - 1; W->hs = calloc(W->hmask + 1, sizeof(uint32_t));
    W->mmask = (1u << 16) - 1; W->mk = calloc(W->mmask + 1, sizeof(uint64_t)); W->mv = calloc(W->mmask + 1, sizeof(uint32_t));
    W->mtouched = malloc(sizeof(uint32_t) * (W->mmask + 1)); W->nmt = 0; W->nn = 0; W->alen = 0;
}
static void rw_reset(RW* W) {
    for (int i = 0; i < W->nn; i++) W->hs[W->hslot[i]] = 0;
    for (int i = 0; i < W->nmt; i++) W->mk[W->mtouched[i]] = 0;
    W->nn = 0; W->alen = 0; W->nmt = 0; W->overflow = 0;
}
static size_t rw_pack(const RCfg* c, uint64_t* buf) {
    size_t n = 0;
    buf[n++] = (uint64_t)c->q | ((uint64_t)c->dir << 8) | ((uint64_t)c->nl << 16) | ((uint64_t)c->nr << 32);
    for (int i = 0; i < c->nl; i++) buf[n++] = (uint64_t)c->L[i].w | ((uint64_t)c->L[i].c << 32);
    for (int i = 0; i < c->nr; i++) buf[n++] = (uint64_t)c->R[i].w | ((uint64_t)c->R[i].c << 32);
    return n;
}
static void rw_unpack(const uint64_t* buf, RCfg* c) {
    c->q = (int)(buf[0] & 0xFF); c->dir = (int)(buf[0] >> 8 & 0xFF); c->nl = (int)(buf[0] >> 16 & 0xFFFF); c->nr = (int)(buf[0] >> 32);
    size_t n = 1;
    for (int i = 0; i < c->nl; i++, n++) { c->L[i].w = (uint32_t)buf[n]; c->L[i].c = (uint32_t)(buf[n] >> 32); }
    for (int i = 0; i < c->nr; i++, n++) { c->R[i].w = (uint32_t)buf[n]; c->R[i].c = (uint32_t)(buf[n] >> 32); }
}
static void rw_add(RW* W, const RCfg* c) {
    uint64_t buf[2 * RW_MAXD + 8]; size_t n = rw_pack(c, buf);
    uint64_t hv = 0x12345;
    for (size_t i = 0; i < n; i++) hv = mix64(hv ^ buf[i]) + i;
    uint32_t i = (uint32_t)hv & W->hmask;
    while (W->hs[i]) {
        const uint64_t* o = W->arena + W->off[W->hs[i] - 1];
        size_t on = 1 + (size_t)(o[0] >> 16 & 0xFFFF) + (size_t)(o[0] >> 32);
        if (on == n && memcmp(o, buf, n * sizeof(uint64_t)) == 0) return;
        i = (i + 1) & W->hmask;
    }
    if (W->nn >= W->ncap || W->alen + n > W->acap) { W->overflow = 1; return; }
    memcpy(W->arena + W->alen, buf, n * sizeof(uint64_t));
    W->off[W->nn] = (uint32_t)W->alen; W->alen += n; W->hslot[W->nn] = i; W->hs[i] = (uint32_t)(++W->nn);
}
/* block macro step; word bit j = cell j (cell 0 = leftmost).  returns 0 ok, 1 halt, 2 loops forever in block, 3 abort */
static int rw_block(TM* tm, RW* W, int len, int q, int dir, uint32_t word, uint32_t* w2, int* q2, int* ex) {
    uint64_t key = ((uint64_t)word << 8) | ((uint64_t)q << 1) | (uint64_t)dir | (1ULL << 63);
    uint32_t i = (uint32_t)mix64(key) & W->mmask;
    while (W->mk[i]) {
        if (W->mk[i] == key) {
            uint32_t v = W->mv[i]; int kind = (int)(v >> 30);
            if (kind == 0) { *w2 = v & 0xFFFFFF; *q2 = (int)(v >> 24 & 7); *ex = (int)(v >> 27 & 1); }
            return kind;
        }
        i = (i + 1) & W->mmask;
    }
    int64_t bound = (int64_t)tm->Q * len * ((int64_t)1 << len) + 1;
    int kind = 3; uint32_t wv = word; int s = q, pos = dir ? 0 : len - 1;
    if (bound <= 4000000) {
        kind = 2;
        for (int64_t t = 0; t < bound; t++) {
            int b = (int)(wv >> pos & 1u);
            tm->read[s][b] = 1;
            int nw = tm->w[s][b], ns = tm->ns[s][b];
            wv = (wv & ~(1u << pos)) | ((uint32_t)nw << pos);
            pos += tm->d[s][b];
            if (ns < 0) { kind = 1; break; }
            s = ns;
            if (pos < 0) { kind = 0; *ex = 0; break; }
            if (pos >= len) { kind = 0; *ex = 1; break; }
        }
    }
    if (W->nmt * 2 > (int)W->mmask) return 3;
    uint32_t v = (uint32_t)kind << 30;
    if (kind == 0) { v |= wv | ((uint32_t)s << 24) | ((uint32_t)*ex << 27); *w2 = wv; *q2 = s; }
    W->mk[i] = key; W->mv[i] = v; W->mtouched[W->nmt++] = i;
    return kind;
}
static int rw_push(RItem* st, int* n, uint32_t w, int T) {
    if (*n > 0 && st[0].w == w) { if (st[0].c != RW_PLUS) { st[0].c++; if ((int)st[0].c >= T) st[0].c = RW_PLUS; } return 1; }
    if (*n == 0 && w == 0) return 1;
    if (*n >= RW_MAXD) return 0;
    memmove(st + 1, st, sizeof(RItem) * (size_t)*n);
    st[0].w = w; st[0].c = (1 >= T) ? RW_PLUS : 1; (*n)++;
    return 1;
}
/* returns 1 closed (non-halting proved), 0 halt reachable in the abstraction, -1 caps exceeded */
static int repwl(TM* tm, int st, int len, int T, RW* W) {
    rw_reset(W);
    if (len < 1 || len > 24 || T < 1) return -1;
    RCfg c0; c0.q = st; c0.dir = 1; c0.nl = c0.nr = 0;
    rw_add(W, &c0);
    for (int id = 0; id < W->nn; id++) {
        RCfg c; rw_unpack(W->arena + W->off[id], &c);
        RItem* S = c.dir ? c.R : c.L; int* nS = c.dir ? &c.nr : &c.nl;
        int nopt = 1;
        if (*nS > 0 && S[0].c == RW_PLUS) nopt = 2;
        for (int o = 0; o < nopt; o++) {
            RCfg d = c; RItem* DS = d.dir ? d.R : d.L; int* dn = d.dir ? &d.nr : &d.nl;
            uint32_t word = 0;
            if (*dn > 0) {
                word = DS[0].w;
                uint32_t rem;
                if (DS[0].c == RW_PLUS) rem = (o == 0) ? RW_PLUS : (uint32_t)(T - 1);
                else rem = DS[0].c - 1;
                if (rem == 0) { memmove(DS, DS + 1, sizeof(RItem) * (size_t)(*dn - 1)); (*dn)--; }
                else DS[0].c = rem;
            }
            uint32_t w2 = 0; int q2 = 0, ex = 0;
            int kind = rw_block(tm, W, len, d.q, d.dir, word, &w2, &q2, &ex);
            if (kind == 1) return 0;
            if (kind == 3) return -1;
            if (kind == 2) continue;
            int okp = ex ? rw_push(d.L, &d.nl, w2, T) : rw_push(d.R, &d.nr, w2, T);
            if (!okp) return -1;
            d.q = q2; d.dir = ex;
            rw_add(W, &d);
            if (W->overflow) return -1;
        }
    }
    return 1;
}

/* ------------------------------------------------------------------ driver */
typedef struct { int n, k, cap, B; } NGCfg;
static NGCfg CFG[32]; static int NCFG = 0;
static int MAXCAP = 0;

typedef struct SBs { char* buf; size_t len, cap; } SB;
static void sb_put(SB* b, const char* s, size_t n) {
    if (b->len + n + 1 > b->cap) { b->cap = (b->len + n + 1) * 2; b->buf = realloc(b->buf, b->cap); }
    memcpy(b->buf + b->len, s, n); b->len += n; b->buf[b->len] = 0;
}
static void sb_printf(SB* b, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
#include <stdarg.h>
static void sb_printf(SB* b, const char* fmt, ...) {
    char tmp[512]; va_list ap; va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap); va_end(ap);
    sb_put(b, tmp, (size_t)n);
}

static void emit_cert(SB* out, NG* W) {
    char tmp[64];
    for (int z = 0; z < 2; z++) {
        sb_put(out, z == 0 ? "L" : "R", 1);
        for (int i = 0; i < W->S[z].ng; i++) {
            int n = snprintf(tmp, sizeof(tmp), "\t%llx", (unsigned long long)W->S[z].g[i]); sb_put(out, tmp, (size_t)n);
        }
        sb_put(out, "\n", 1);
    }
    sb_put(out, "M", 1);
    for (int i = 0; i < W->nM; i++) {
        int n = snprintf(tmp, sizeof(tmp), "\t%x:%llx:%llx", W->mids[i].qs,
                         (unsigned long long)W->mids[i].L, (unsigned long long)W->mids[i].R);
        sb_put(out, tmp, (size_t)n);
    }
    sb_put(out, "\n", 1);
}


static void rw_emit(SB* out, RW* W, int len) {
    char tmp[64];
    sb_put(out, "W", 1);
    for (int id = 0; id < W->nn; id++) {
        RCfg c; rw_unpack(W->arena + W->off[id], &c);
        int n = snprintf(tmp, sizeof(tmp), "\t%c%c", 'A' + c.q, c.dir ? '>' : '<'); sb_put(out, tmp, (size_t)n);
        for (int z = 0; z < 2; z++) {
            const RItem* S = z ? c.R : c.L; int cnt = z ? c.nr : c.nl;
            sb_put(out, "|", 1);
            for (int i = 0; i < cnt; i++) {
                if (i) sb_put(out, ",", 1);
                for (int j = 0; j < len; j++) tmp[j] = (char)('0' + (S[i].w >> j & 1u));
                sb_put(out, tmp, (size_t)len);
                if (S[i].c == RW_PLUS) sb_put(out, ":+", 2);
                else { n = snprintf(tmp, sizeof(tmp), ":%u", S[i].c); sb_put(out, tmp, (size_t)n); }
            }
        }
    }
    sb_put(out, "\n", 1);
}

typedef struct { int len, T, cap; } RWCfg;
static RWCfg RCFG[32]; static int NRCFG = 0; static int RWMAXCAP = 16; static int REPWL_FIRST = 0;

static int SKIP_GRAPH = 0;

static void solve(TM* tm, int st, SimW* SW, NG* W, RW* RWs, int certs, SB* out) {
    Res r = {0};
    sim_phase(tm, st, SW, &r);
    if (r.verdict == V_HALT) { sb_printf(out, "HALT\t%lld\t%d\n", (long long)r.steps, r.ones); return; }
    if (r.verdict == V_CYCLER) { sb_printf(out, "NH_CYCLER\t%lld\t%lld\n", (long long)r.t0, (long long)r.t1); return; }
    if (r.verdict == V_TC) { sb_printf(out, "NH_TC\t%c\t%lld\t%lld\n", r.side ? 'R' : 'L', (long long)r.t0, (long long)r.t1); return; }
    for (int pass = 0; pass < 2; pass++) {
        if ((pass == 0) != (REPWL_FIRST != 0)) {
        for (int c = 0; c < NCFG; c++) {
            int saved = W->mcap; W->mcap = CFG[c].cap < saved ? CFG[c].cap : saved;
            int ok = ngram_cps(tm, st, CFG[c].n, CFG[c].k, CFG[c].B, W);
            W->mcap = saved;
            if (ok == 1) {
                sb_printf(out, "NH_NGRAM\t%d\t%d\t%d\t%d\t%d\t%d\n", CFG[c].n, CFG[c].k, W->S[0].ng, W->S[1].ng, W->nM, CFG[c].B);
                if (certs) emit_cert(out, W);
                return;
            }
        }
        } else {
        for (int c = 0; c < NRCFG; c++) {
            int saved = RWs->ncap; RWs->ncap = RCFG[c].cap < saved ? RCFG[c].cap : saved;
            int ok = repwl(tm, st, RCFG[c].len, RCFG[c].T, RWs);
            RWs->ncap = saved;
            if (ok == 1) {
                sb_printf(out, "NH_REPWL\t%d\t%d\t%d\n", RCFG[c].len, RCFG[c].T, RWs->nn);
                if (certs) rw_emit(out, RWs, RCFG[c].len);
                return;
            }
        }
        }
    }
    sb_printf(out, "UNKNOWN\t%lld\t%d\t%d\n", (long long)r.steps, r.span, r.ones);
}

static int agrees(const TM* a, const TM* b) {
    if (a->Q != b->Q) return 0;
    for (int q = 0; q < a->Q; ++q)
        for (int s = 0; s < 2; ++s)
            if (a->read[q][s] && (a->ns[q][s] != b->ns[q][s] ||
                    a->w[q][s] != b->w[q][s] || a->d[q][s] != b->d[q][s])) return 0;
    return 1;
}

static void decide(const char* tstr, int tlen, TM* tm, int st, SimW* SW, NG* W, RW* RWs, int certs, SB* out) {
    char head[96];
    snprintf(head, sizeof(head), "V\t%.*s\t%c\t", tlen, tstr, 'A' + st);
    if (!SKIP_GRAPH && graph_nonhalt(tm, st)) { sb_printf(out, "%sNH_GRAPH\n", head); return; }
    sb_put(out, head, strlen(head));
    Recent* recent = &SW->recent[st];
    if (recent->size && agrees(&recent->table, tm)) {
        sb_put(out, recent->body, recent->size);
        return;
    }
    memset(tm->read, 0, sizeof(tm->read));
    size_t begin = out->len;
    solve(tm, st, SW, W, RWs, certs, out);
    size_t size = out->len - begin;
    if (size <= sizeof(recent->body)) {
        recent->table = *tm;
        memcpy(recent->body, out->buf + begin, size);
        recent->size = size;
    }
}

static int64_t read_limit(const char* text) {
    char* end;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (errno || end == text || *end || value < 0 || value > INT64_MAX) {
        fprintf(stderr, "expected an integer in 0..INT64_MAX, got %s\n", text);
        exit(2);
    }
    return (int64_t)value;
}

int main(int argc, char** argv) {
    int64_t T = 100000; int nt = 4, certs = 0;
    const char* cfg = "2,0,20000;4,0,50000;3,1,100000;8,0,200000;5,1,300000;12,0,400000";
    const char* rcfg = "";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-T") && i + 1 < argc) T = read_limit(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-S") && i + 1 < argc) SPANLIM = read_limit(argv[++i]);
        else if (!strcmp(argv[i], "-c")) certs = 1;
        else if (!strcmp(argv[i], "-G")) SKIP_GRAPH = 1;
        else if (!strcmp(argv[i], "-W")) REPWL_FIRST = 1;     /* try RepWL configs before n-gram configs */
        else if (!strcmp(argv[i], "-g") && i + 1 < argc) cfg = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) rcfg = argv[++i];
        else { fprintf(stderr, "usage: nh_decide [-T steps] [-t threads] [-c] [-g n,k,cap;...] [-w len,T,cap;...] < tables\n"); return 2; }
    }
    {
        char* dup = strdup(cfg); char* save = NULL;
        for (char* tok = strtok_r(dup, ";", &save); tok && NCFG < 32; tok = strtok_r(NULL, ";", &save)) {
            int n, k, cap, B = 1;
            if (sscanf(tok, "%d,%d,%d,%d", &n, &k, &cap, &B) >= 3) {
                if (k > MAX_HISTORY) { fprintf(stderr, "bad n-gram config %s: history length above %d does not fit the certificate format\n", tok, MAX_HISTORY); return 2; }
                if (n < 1 || n > 60 || k < 0 || n * (1 + 4 * k) > 60 || B < 1 || B > 15 || (B > 1 && n * (1 + 4 * k) > 56)) { fprintf(stderr, "bad n-gram config %s\n", tok); return 2; }
                CFG[NCFG].n = n; CFG[NCFG].k = k; CFG[NCFG].cap = cap; CFG[NCFG].B = B; NCFG++;
                if (cap > MAXCAP) MAXCAP = cap;
            }
        }
        free(dup);
    }
    if (MAXCAP < 16) MAXCAP = 16;
    {
        char* dup = strdup(rcfg); char* save = NULL;
        for (char* tok = strtok_r(dup, ";", &save); tok && NRCFG < 32; tok = strtok_r(NULL, ";", &save)) {
            int len, T2, cap;
            if (sscanf(tok, "%d,%d,%d", &len, &T2, &cap) == 3) {
                if (len < 1 || len > 24 || T2 < 1 || T2 > 60000) { fprintf(stderr, "bad RepWL config %s\n", tok); return 2; }
                RCFG[NRCFG].len = len; RCFG[NRCFG].T = T2; RCFG[NRCFG].cap = cap; NRCFG++;
                if (cap > RWMAXCAP) RWMAXCAP = cap;
            }
        }
        free(dup);
    }
#ifdef _OPENMP
    if (nt < 1) nt = 1;
    omp_set_num_threads(nt);
#else
    nt = 1;
#endif
    if (tape_half(T) > INT_MAX / 2 - 16 ||
            (uint64_t)(2 * tape_half(T) + 32) > SIZE_MAX / sizeof(*ZOB)) {
        fprintf(stderr, "tape window exceeds simulator range, supply a smaller -S span\n");
        return 2;
    }
    { uint64_t seed = 0xB7B7B7B7ULL; size_t sz = (size_t)(2 * tape_half(T) + 32); ZOB = malloc(sz * sizeof(uint64_t));
      if (!ZOB) { fprintf(stderr, "cannot allocate simulator tape keys\n"); return 2; }
      for (size_t i = 0; i < sz; i++) ZOB[i] = splitmix(&seed); }
    SimW* SWs = calloc((size_t)nt, sizeof(SimW)); NG* NGs = calloc((size_t)nt, sizeof(NG)); RW* RWS = calloc((size_t)nt, sizeof(RW));
    if (!SWs || !NGs || !RWS) { fprintf(stderr, "cannot allocate worker storage\n"); return 2; }
    for (int i = 0; i < nt; i++) { simw_init(&SWs[i], T); ng_init(&NGs[i], MAXCAP, MAXCAP); rw_init(&RWS[i], RWMAXCAP); }

    enum { CHUNK = 2048 };
    char (*lines)[160] = malloc(sizeof(char[160]) * CHUNK);
    SB* outs = calloc(CHUNK, sizeof(SB));
    for (;;) {
        int n = 0;
        while (n < CHUNK && fgets(lines[n], 160, stdin)) {
            if (lines[n][0] == '#' || lines[n][0] == '\n') continue;
            n++;
        }
        if (n == 0) break;
        #pragma omp parallel for schedule(dynamic, 8)
        for (int i = 0; i < n; i++) {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            SB* out = &outs[i]; out->len = 0;
            TM tm = {0}; char* ln = lines[i];
            int tlen = (int)strcspn(ln, "\t \n");
            if (parse_tm(ln, &tm) <= 0) { sb_printf(out, "E\tbad table: %.*s\n", tlen, ln); continue; }
            char sc = '*';
            const char* p = ln + tlen; while (*p == '\t' || *p == ' ') p++;
            if (*p && *p != '\n') sc = *p;
            if (sc == '*') { for (int st = 0; st < tm.Q; st++) decide(ln, tlen, &tm, st, &SWs[tid], &NGs[tid], &RWS[tid], certs, out); }
            else if (sc >= 'A' && sc < 'A' + tm.Q) decide(ln, tlen, &tm, sc - 'A', &SWs[tid], &NGs[tid], &RWS[tid], certs, out);
            else sb_printf(out, "E\tbad start: %.*s %c\n", tlen, ln, sc);
        }
        for (int i = 0; i < n; i++) if (outs[i].len) fwrite(outs[i].buf, 1, outs[i].len, stdout);
        fflush(stdout);
    }
    return 0;
}
