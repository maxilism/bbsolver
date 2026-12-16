/*
 * Simulate a binary machine by reusing exact block crossings ("hashlife on a tape").
 * Each process takes one table with at most eight states and a start state on a
 * blank two-way tape.
 *
 * Until the head leaves a block, every cell it reads belongs to that block.
 * The contents X, entry state q and entry side s therefore determine the whole
 * crossing, including its length n, exit side e, exit state q' and final contents X'.
 * A halt or a repeated configuration inside the block ends the search.
 *
 * Level 0 consists of aligned blocks of B cells, which we simulate literally.
 * A level-j block joins two blocks of level j-1. Follow the head from half to
 * half, adding the lengths of the crossings with a 128-bit counter. Equal blocks
 * share one node by hash-consing, so we can reuse a crossing wherever that
 * node occurs. A cycle gives two times at which the same configuration occurs.
 *
 * The tab-separated output needs independent replay before accepting a claim.
 *
 *     V <table> <start> HALT <steps> <ones>
 *     V <table> <start> NH_CYCLER <t0> <t1>
 *     V <table> <start> UNKNOWN <steps> <level> 0    resource limit reached
 *     # key=value ...                                statistics
 *
 * Build and run with
 *
 *     gcc -O2 -o hl_sim hl_sim.c
 *     hl_sim [-b B] [-o offset] [-m MiB] [-T maxsteps] [-s seconds] [-p progress_seconds] [-R] TABLE START
 *
 * B ranges from 1 to 16 cells and defaults to 8. The start cell lies at offset
 * B/2 unless specified. The decimal step limit -T is capped at 2^127, and -R
 * keeps the block grid fixed.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "checked_alloc.h"
#include <time.h>
#include <limits.h>
#include <errno.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#ifndef __SIZEOF_INT128__
#error "The accelerated engine needs compiler support for 128-bit integers"
#endif

typedef unsigned __int128 u128;
#define NIL 0xFFFFFFFFu
#define MAXLEV 110                    /* upper bound on the depth of the block tree */
#define RESERVE 1024                  /* free node slots required before each main-loop iteration */
enum { EX_LEFT = 0, EX_RIGHT = 1, EX_HALT = 2, EX_CYCLE = 3 };

/* Binary transition table */
static int NQ; static int8_t TW[8][2], TD[8][2], TN[8][2];

static int parse_tm(const char* s) {
    int q = 0; const char* p = s;
    while (*p) {
        if (q && *p++ != '_') return 0;
        if (q >= 8) return 0;
        for (int b = 0; b < 2; b++) {
            if (!p[0] || !p[1] || !p[2]) return 0;
            if (p[0] == '-' && p[1] == '-' && p[2] == '-') { TW[q][b] = 1; TD[q][b] = 1; TN[q][b] = -1; }
            else {
                if ((p[0] != '0' && p[0] != '1') || (p[1] != 'L' && p[1] != 'R')) return 0;
                TW[q][b] = (int8_t)(p[0] - '0'); TD[q][b] = (p[1] == 'R') ? 1 : -1;
                if (p[2] == 'Z') TN[q][b] = -1;
                else if (p[2] >= 'A' && p[2] <= 'H') TN[q][b] = (int8_t)(p[2] - 'A');
                else return 0;
            }
            p += 3;
        }
        q++;
    }
    NQ = q;
    for (int i = 0; i < q; i++) for (int b = 0; b < 2; b++) if (TN[i][b] >= q) return 0;
    return q > 0;
}

/* Hash-consed blocks */
static uint32_t *nl, *nr, *nh; static uint8_t* nlev; static uint32_t nn, ncap, nhmask;
static uint64_t ngc = 0;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
static inline uint32_t node_hash(uint8_t lev, uint32_t l, uint32_t r) {
    return (uint32_t)mix64(((uint64_t)l << 32 | r) + 0x9E3779B97F4A7C15ULL * (lev + 1));
}
/* At level zero, l holds the bits and r is NIL. The caller reserves a free slot. */
static uint32_t mk(uint8_t lev, uint32_t l, uint32_t r) {
    uint32_t i = node_hash(lev, l, r) & nhmask;
    while (nh[i]) {
        uint32_t id = nh[i] - 1;
        if (nl[id] == l && nr[id] == r && nlev[id] == lev) return id;
        i = (i + 1) & nhmask;
    }
    if (nn >= ncap) { fprintf(stderr, "hl_sim: node table overflow (internal reserve too small)\n"); exit(3); }
    uint32_t id = nn++;
    nl[id] = l; nr[id] = r; nlev[id] = lev; nh[i] = id + 1;
    return id;
}

/* Transition cache. Collisions can evict a result, but every hit must match the full key. */
typedef struct { uint32_t node; uint8_t q2, exit; u128 steps; } Res;
typedef struct { uint64_t key; uint32_t node; uint8_t q2, exit; uint16_t pad; uint64_t lo, hi; } MEnt;
static MEnt* memo; static uint64_t mmask;
static inline uint64_t mkey(uint32_t id, int q, int side) { return (1ULL << 63) | ((uint64_t)id << 8) | ((uint64_t)q << 1) | (uint64_t)side; }
static inline int memo_get(uint32_t id, int q, int side, Res* r) {
    uint64_t k = mkey(id, q, side), h = mix64(k) & mmask;
    MEnt* e = &memo[h];
    if (e->key != k) { e = &memo[h ^ 1]; if (e->key != k) return 0; }
    r->node = e->node; r->q2 = e->q2; r->exit = e->exit; r->steps = ((u128)e->hi << 64) | e->lo;
    return 1;
}
static inline void memo_put(uint32_t id, int q, int side, const Res* r) {
    uint64_t k = mkey(id, q, side), h = mix64(k) & mmask;
    MEnt* e = &memo[h];
    if (e->key && e->key != k) { MEnt* f = &memo[h ^ 1]; if (!f->key || f->key == k) e = f; }
    e->key = k; e->node = r->node; e->q2 = r->q2; e->exit = r->exit; e->lo = (uint64_t)r->steps; e->hi = (uint64_t)(r->steps >> 64);
}

/* Literal simulation inside a level-zero block */
static int B0 = 8;
/*
 * Start at cell pos in state *qp. On exit, record the new contents, step
 * count and outgoing state. On a halt only the contents and count matter.
 * For EX_CYCLE, *c0 and *c1 give two visits to the same configuration,
 * measured from the start of this call.
 *
 * There are states * B * 2^B possible configurations inside the block.
 * Capping B at 16 limits the work between checks of the wall clock.
 */
static int base_run(uint32_t* content, int* qp, int pos, u128* steps, uint64_t* c0, uint64_t* c1) {
    const uint32_t start_w = *content; const int start_q = *qp, start_pos = pos;
    uint32_t w = start_w; int q = start_q; uint64_t t = 0;
    const uint64_t FAST = 1ULL << 22;
    while (t < FAST) {
        int b = (int)(w >> pos & 1u);
        int nw = TW[q][b], ns = TN[q][b];
        w = (w & ~(1u << pos)) | ((uint32_t)nw << pos);
        pos += TD[q][b]; t++;
        if (ns < 0) { *content = w; *steps = t; return EX_HALT; }
        q = ns;
        if (pos < 0) { *content = w; *qp = q; *steps = t; return EX_LEFT; }
        if (pos >= B0) { *content = w; *qp = q; *steps = t; return EX_RIGHT; }
    }
    /* A long stay warrants a second pass with Brent's cycle detector. */
    w = start_w; q = start_q; pos = start_pos; t = 0;
    uint32_t sw = w; int sq = q, spos = pos; uint64_t st = 0, next = 1;
    for (;;) {
        int b = (int)(w >> pos & 1u);
        int nw = TW[q][b], ns = TN[q][b];
        w = (w & ~(1u << pos)) | ((uint32_t)nw << pos);
        pos += TD[q][b]; t++;
        if (ns < 0) { *content = w; *steps = t; return EX_HALT; }
        q = ns;
        if (pos < 0) { *content = w; *qp = q; *steps = t; return EX_LEFT; }
        if (pos >= B0) { *content = w; *qp = q; *steps = t; return EX_RIGHT; }
        if (w == sw && q == sq && pos == spos) { *c0 = st; *c1 = t; return EX_CYCLE; }
        if (t == next) { sw = w; sq = q; spos = pos; st = t; next *= 2; }
    }
}

/* Evaluation stack */
typedef struct {
    uint32_t L, R, keyid;          /* current halves and the original node used as the cache key */
    uint8_t lev, which, entry, q;  /* which half holds the head, side it entered that half from, state */
    uint8_t q0, side0;             /* state and side on entry to the whole block */
    u128 steps;                    /* steps since block entry */
    uint32_t bL, bR; uint8_t bwe, bq, bvalid; u128 bclock; uint64_t bcount, bpow;   /* Brent snapshot */
} Frame;
static Frame stk[MAXLEV + 4]; static int sp = 0;
static uint32_t blank[MAXLEV + 4]; static int nblank = 0;

static uint32_t blank_node(int lev) {
    while (nblank <= lev) {
        blank[nblank] = nblank == 0 ? mk(0, 0, NIL) : mk((uint8_t)nblank, blank[nblank - 1], blank[nblank - 1]);
        nblank++;
    }
    return blank[lev];
}
static void brent_reset(Frame* f) { f->bvalid = 0; f->bcount = 0; f->bpow = 1; }

/* Compaction renumbers live nodes, invalidating cached crossings and Brent snapshots. */
static void gc(void) {
    uint8_t* mark = bb_calloc(nn ? nn : 1, 1);
    for (int i = 0; i < sp; i++) { mark[stk[i].L] = mark[stk[i].R] = 1; if (stk[i].keyid != NIL) mark[stk[i].keyid] = 1; brent_reset(&stk[i]); }
    for (int i = 0; i < nblank; i++) mark[blank[i]] = 1;
    for (uint32_t id = nn; id-- > 0; ) if (mark[id] && nlev[id] > 0) { mark[nl[id]] = 1; mark[nr[id]] = 1; }
    uint32_t* remap = bb_malloc((nn ? nn : 1), sizeof(uint32_t)); uint32_t m = 0;
    for (uint32_t id = 0; id < nn; id++) if (mark[id]) {
        uint8_t lev = nlev[id]; uint32_t l = nl[id], r = nr[id];
        remap[id] = m; nlev[m] = lev; nl[m] = lev ? remap[l] : l; nr[m] = lev ? remap[r] : NIL; m++;
    }
    nn = m;
    memset(nh, 0, sizeof(uint32_t) * ((size_t)nhmask + 1));
    for (uint32_t id = 0; id < nn; id++) {
        uint32_t i = node_hash(nlev[id], nl[id], nr[id]) & nhmask;
        while (nh[i]) i = (i + 1) & nhmask;
        nh[i] = id + 1;
    }
    for (int i = 0; i < sp; i++) { stk[i].L = remap[stk[i].L]; stk[i].R = remap[stk[i].R]; if (stk[i].keyid != NIL) stk[i].keyid = remap[stk[i].keyid]; }
    for (int i = 0; i < nblank; i++) blank[i] = remap[blank[i]];
    memset(memo, 0, sizeof(MEnt) * ((size_t)mmask + 1));
    free(mark); free(remap); ngc++;
}

/*
 * A head that keeps crossing a boundary high in the tree can force us to
 * evaluate both sides separately at every pass. For roots of at most
 * RECENTER_MAX cells we can shift the grid while preserving the machine
 * configuration. Place the head near the middle of a leaf and alternate
 * left and right turns on the path to that leaf. This puts the head near
 * one third or two thirds of the way across the larger blocks.
 */
#define RECENTER_MAX (1ULL << 26)
static __int128 origin = 0;        /* index of the start cell inside the current root block */
/* node of the whole current tape and the head's cell index inside it (valid between main-loop iterations) */
static uint32_t current_root(u128* head_pos) {
    uint32_t node = mk(stk[sp - 1].lev, stk[sp - 1].L, stk[sp - 1].R);
    for (int i = sp - 2; i >= 0; i--) node = stk[i].which ? mk(stk[i].lev, stk[i].L, node) : mk(stk[i].lev, node, stk[i].R);
    u128 hp = 0;
    for (int i = 0; i < sp; i++) if (stk[i].which) hp += (u128)B0 << (stk[i].lev - 1);
    /* the head is about to enter the top frame's half `which` at its left (entry 0) or right (entry 1) edge */
    if (stk[sp - 1].entry) hp += ((u128)B0 << (stk[sp - 1].lev - 1)) - 1;
    *head_pos = hp;
    return node;
}
static uint8_t* fl_bits;
static void flatten(uint32_t node, int lev, uint64_t base) {
    if (lev < nblank && blank[lev] == node) return;
    if (lev == 0) { uint32_t w = nl[node]; for (int j = 0; j < B0; j++) fl_bits[base + (uint64_t)j] = (uint8_t)(w >> j & 1u); return; }
    flatten(nl[node], lev - 1, base);
    flatten(nr[node], lev - 1, base + ((uint64_t)B0 << (lev - 1)));
}
/*
 * Return -1 if the grid stays put. Otherwise return the result of base_run
 * in the new leaf, with the same meaning for *st, *c0 and *c1. EX_HALT
 * also sets *halt_root to the final tape. EX_HALT and EX_CYCLE end the run.
 */
static int recenter(int flip, u128* st, uint64_t* c0, uint64_t* c1, uint32_t* halt_root) {
    int J = stk[0].lev;
    if (J > 40 || ((uint64_t)B0 << J) > RECENTER_MAX) return -1;
    uint64_t cells = (uint64_t)B0 << J;
    u128 hp128 = 0;
    uint32_t node = current_root(&hp128);
    uint64_t hp = (uint64_t)hp128;
    int q = stk[sp - 1].q;
    fl_bits = calloc(cells, 1);
    if (!fl_bits) return -1;
    flatten(node, J, 0);
    uint64_t lo = hp, hi = hp;
    for (uint64_t x = 0; x < hp; x++) if (fl_bits[x]) { lo = x; break; }
    for (uint64_t x = cells; x-- > hp + 1; ) if (fl_bits[x]) { hi = x; break; }
    /* Among the 2^J2 leaves, choose k with binary digits 0101... or 1010... */
    int J2; uint64_t k = 0, target = 0, S = 0; int found = 0;
    for (J2 = 2; J2 <= 40 && !found; J2++) {
        S = (uint64_t)B0 << J2;
        if (S > RECENTER_MAX) break;
        for (int pat = 0; pat < 2 && !found; pat++) {
            k = 0;
            for (int b = 0; b < J2; b++) k = (k << 1) | (uint64_t)((b + pat + flip) & 1);
            target = k * (uint64_t)B0 + (uint64_t)(B0 / 2);
            if (k >= 1 && k + 1 < (1ULL << J2) && hp - lo <= target && hi - hp < S - target) found = 1;
        }
        if (found) break;
    }
    if (!found || nn + 2 * (S / (uint64_t)B0) + RESERVE > ncap) { free(fl_bits); return -1; }
    uint64_t nleaf = 1ULL << J2;
    uint32_t* ids = malloc(sizeof(uint32_t) * nleaf);
    uint32_t* cont = calloc(nleaf, sizeof(uint32_t));
    if (!ids || !cont) { free(fl_bits); free(ids); free(cont); return -1; }
    for (uint64_t x = lo; x <= hi; x++) if (fl_bits[x]) { uint64_t y = x - hp + target; cont[y / (uint64_t)B0] |= 1u << (y % (uint64_t)B0); }
    free(fl_bits);
    /* leave the head's own block by literal simulation, then rebuild the tree and the evaluation stack */
    uint32_t w = cont[k];
    int ex = base_run(&w, &q, B0 / 2, st, c0, c1);
    if (ex == EX_CYCLE) { free(ids); free(cont); return EX_CYCLE; }
    cont[k] = w;
    for (uint64_t i = 0; i < nleaf; i++) ids[i] = mk(0, cont[i], NIL);
    free(cont);
    uint32_t* path = bb_malloc((size_t)(J2 + 1), sizeof(uint32_t));     /* node at each level above the entered block */
    uint64_t kn = (ex == EX_RIGHT) ? k + 1 : k - 1;
    for (int lev = 1; lev <= J2; lev++) {
        uint64_t cnt = nleaf >> lev;
        for (uint64_t i = 0; i < cnt; i++) ids[i] = mk((uint8_t)lev, ids[2 * i], ids[2 * i + 1]);
        path[lev] = ids[kn >> lev];
    }
    uint32_t root = ids[0];
    free(ids);
    origin = origin - (__int128)hp + (__int128)target;
    if (ex == EX_HALT) { *halt_root = root; free(path); return EX_HALT; }
    sp = 0;
    for (int lev = J2; lev >= 1; lev--) {
        Frame* f = &stk[sp++];
        f->L = nl[path[lev]]; f->R = nr[path[lev]]; f->keyid = NIL; f->lev = (uint8_t)lev;
        f->which = (uint8_t)(kn >> (lev - 1) & 1); f->entry = (ex == EX_RIGHT) ? 0 : 1;
        f->q = (uint8_t)q; f->q0 = 0; f->side0 = 0; f->steps = 0;
        brent_reset(f);
    }
    free(path);
    return ex;
}

/* Output and timing */
static void u128_str(u128 x, char* out) {
    char tmp[48]; int n = 0;
    if (x == 0) tmp[n++] = '0';
    while (x) { tmp[n++] = (char)('0' + (int)(x % 10)); x /= 10; }
    for (int i = 0; i < n; i++) out[i] = tmp[n - 1 - i];
    out[n] = 0;
}
static u128 parse_u128(const char* s) {
    u128 x = 0; const u128 lim = ((u128)1 << 127);
    for (; *s >= '0' && *s <= '9'; s++) { if (x > lim / 10) return lim; x = x * 10 + (u128)(*s - '0'); }
    return x > lim ? lim : x;
}
static double now_s(void) {
#ifdef _WIN32
    LARGE_INTEGER frequency, ticks;
    if (QueryPerformanceFrequency(&frequency) && QueryPerformanceCounter(&ticks))
        return (double)ticks.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
    fputs("cannot read the monotonic clock\n", stderr);
    exit(2);
}

static u128 count_ones(uint32_t root) {
    /* children always have smaller ids than their parent, so one forward pass suffices */
    u128* cnt = bb_malloc(((size_t)root + 1), sizeof(u128));
    for (uint32_t id = 0; id <= root; id++)
        cnt[id] = nlev[id] ? cnt[nl[id]] + cnt[nr[id]] : (u128)__builtin_popcount(nl[id]);
    u128 r = cnt[root]; free(cnt); return r;
}

static int integer_arg(const char* text) {
    char* end;
    errno = 0;
    long v = strtol(text, &end, 10);
    if (errno || end == text || *end || v < 0 || v > INT_MAX) {
        fprintf(stderr, "invalid argument %.64s\n", text);
        exit(2);
    }
    return (int)v;
}

int main(int argc, char** argv) {
    long mem_mib = 64; int off = -1, do_recenter = 1; double max_secs = 0, prog_secs = 0;
    uint64_t force_rc = 0;              /* -F n forces an attempt to shift the grid every n iterations in tests */
    u128 max_steps = parse_u128("1000000000000000000000000000000");   /* 10^30 */
    const char *table = NULL, *startc = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-b") && i + 1 < argc) B0 = integer_arg(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) off = integer_arg(argv[++i]);
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) mem_mib = integer_arg(argv[++i]);
        else if (!strcmp(argv[i], "-T") && i + 1 < argc) max_steps = parse_u128(argv[++i]);
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) max_secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prog_secs = atof(argv[++i]);
        else if (!strcmp(argv[i], "-R")) do_recenter = 0;
        else if (!strcmp(argv[i], "-F") && i + 1 < argc) force_rc = strtoull(argv[++i], NULL, 10);   /* test hook */
        else if (!table) table = argv[i];
        else if (!startc) startc = argv[i];
        else { fprintf(stderr, "usage: hl_sim [-b B] [-o off] [-m MiB] [-T steps] [-s secs] [-p secs] TABLE START\n"); return 2; }
    }
    if (off < 0) off = B0 / 2;
    if (!table || !startc || !parse_tm(table) || strlen(startc) != 1 || startc[0] < 'A' || startc[0] >= 'A' + NQ ||
        B0 < 1 || B0 > 16 || off >= B0 || mem_mib < 16 || (uint64_t)mem_mib > (SIZE_MAX >> 20)) {
        fprintf(stderr, "hl_sim: bad arguments\n"); return 2;
    }
    /*
     * Allow about a third for nodes at 17 bytes each including the hash
     * table, leaving the rest for cached crossings at 32 bytes each.
     */
    uint64_t bytes = (uint64_t)mem_mib << 20;
    uint64_t want_nodes = bytes / 3 / 17;
    if (want_nodes > 0xFFFFFF00u / 2) want_nodes = 0xFFFFFF00u / 2;
    ncap = (uint32_t)want_nodes;
    uint64_t hs = 1; while (hs < 2 * (uint64_t)ncap) hs <<= 1;
    if (hs > 0x80000000ULL) hs = 0x80000000ULL;
    nhmask = (uint32_t)(hs - 1);
    if ((uint64_t)ncap > hs / 2) ncap = (uint32_t)(hs / 2);
    uint64_t ms = 1; while (ms <= (bytes - bytes / 3) / (2 * sizeof(MEnt))) ms <<= 1;
    mmask = ms - 1;
    nl = bb_malloc(ncap, sizeof(uint32_t)); nr = bb_malloc(ncap, sizeof(uint32_t)); nlev = bb_malloc(ncap, 1);
    nh = bb_calloc((size_t)nhmask + 1, sizeof(uint32_t)); memo = bb_calloc((size_t)mmask + 1, sizeof(MEnt));
    if (ncap < 4 * RESERVE) { fprintf(stderr, "hl_sim: cannot allocate %ld MiB\n", mem_mib); return 2; }

    const int start = startc[0] - 'A';
    double t_begin = now_s(), t_prog = t_begin;
    uint64_t ngc_seen = 0;              /* the clock is also read after every garbage collection */
    u128 clock = 0; uint64_t iters = 0; const char* why = "steps";
    char sbuf[48], obuf[48];
    int result = -1;                    /* EX_HALT / EX_CYCLE once decided */
    int left_root = -1;                 /* EX_LEFT / EX_RIGHT if the run stopped just after the head left the root block */
    u128 cyc0 = 0, cyc1 = 0, ones = 0;
    const uint64_t RC_MIN = 256;        /* raw steps per iteration below which the grid is moved */
    u128 rc_clock = 0; uint64_t rc_next = 0, rc_back = 1ULL << 20, nrecenter = 0;

    /* The first block needs a literal run because the head starts at offset off. */
    {
        uint32_t w = 0; int q = start; u128 st = 0; uint64_t c0 = 0, c1 = 0;
        int ex = base_run(&w, &q, off, &st, &c0, &c1);
        if (ex == EX_CYCLE) { result = EX_CYCLE; cyc0 = c0; cyc1 = c1; }
        else {
            clock = st;
            uint32_t leaf = mk(0, w, NIL);
            if (ex == EX_HALT) { result = EX_HALT; ones = (u128)__builtin_popcount(w); }
            else {
                Frame* f = &stk[0]; sp = 1;
                f->lev = 1; f->keyid = NIL; f->steps = 0; f->q = (uint8_t)q; f->q0 = 0; f->side0 = 0;
                if (ex == EX_RIGHT) { f->L = leaf; f->R = blank_node(0); f->which = 1; f->entry = 0; origin = off; }
                else { f->L = blank_node(0); f->R = leaf; f->which = 0; f->entry = 1; origin = B0 + off; }
                brent_reset(f);
            }
        }
    }

    /*
     * Each cache hit replays an earlier crossing whose length is below
     * max_steps. Adding it to a clock below max_steps fits in 128 bits
     * even at the largest allowed limit of 2^127.
     */
    if (max_steps > ((u128)1 << 127)) max_steps = (u128)1 << 127;
    while (result < 0) {
        if (nn + RESERVE > ncap) {
            gc();
            if (nn + RESERVE > ncap - ncap / 8) { why = "memory"; break; }
        }
        if (clock >= max_steps) { why = "steps"; break; }
        if (force_rc && iters % force_rc == force_rc - 1) {
            u128 st = 0; uint64_t c0 = 0, c1 = 0; uint32_t hroot = 0;
            gc();
            int ex = recenter((int)(nrecenter & 1), &st, &c0, &c1, &hroot);
            if (ex >= 0) {
                nrecenter++;
                if (ex == EX_CYCLE) { result = EX_CYCLE; cyc0 = clock + c0; cyc1 = clock + c1; break; }
                clock += st; rc_clock = clock;
                if (ex == EX_HALT) { result = EX_HALT; ones = count_ones(hroot); break; }
                if (clock >= max_steps) { why = "steps"; break; }
            }
        }
        if (do_recenter && (iters & 0xFFFFF) == 0xFFFFF) {
            /* Try a new grid if the last 2^20 iterations averaged fewer than RC_MIN steps. */
            u128 gained = clock - rc_clock; rc_clock = clock;
            if (gained < (u128)RC_MIN << 20) {
                if (iters >= rc_next) {
                    u128 st = 0; uint64_t c0 = 0, c1 = 0; uint32_t hroot = 0;
                    gc();
                    int ex = recenter((int)(nrecenter & 1), &st, &c0, &c1, &hroot);
                    if (ex >= 0) {
                        nrecenter++;
                        if (ex == EX_CYCLE) { result = EX_CYCLE; cyc0 = clock + c0; cyc1 = clock + c1; break; }
                        clock += st; rc_clock = clock;
                        if (ex == EX_HALT) { result = EX_HALT; ones = count_ones(hroot); break; }
                        if (clock >= max_steps) { why = "steps"; break; }
                    }
                    rc_back = rc_back < (1ULL << 34) ? rc_back * 2 : rc_back;
                    rc_next = iters + rc_back;
                }
            } else rc_back = 1ULL << 20;
        }
        if (((++iters & 0xFFFF) == 0 || ngc != ngc_seen) && (max_secs > 0 || prog_secs > 0)) {
            ngc_seen = ngc;
            double t = now_s();
            if (max_secs > 0 && t - t_begin >= max_secs) { why = "time"; break; }
            if (prog_secs > 0 && t - t_prog >= prog_secs) {
                t_prog = t; u128_str(clock, sbuf);
                fprintf(stderr, "# progress steps=%s level=%d nodes=%u gcs=%llu secs=%.0f\n", sbuf, stk[0].lev, nn, (unsigned long long)ngc, t - t_begin);
            }
        }
        Frame* f = &stk[sp - 1];
        uint32_t child = f->which ? f->R : f->L;
        Res r;
        if (memo_get(child, f->q, f->entry, &r)) clock += r.steps;
        else if (f->lev == 1) {
            uint32_t w = nl[child]; int q = f->q; u128 st = 0; uint64_t c0 = 0, c1 = 0;
            int ex = base_run(&w, &q, f->entry ? B0 - 1 : 0, &st, &c0, &c1);
            if (ex == EX_CYCLE) { result = EX_CYCLE; cyc0 = clock + c0; cyc1 = clock + c1; break; }
            r.node = mk(0, w, NIL); r.q2 = (uint8_t)q; r.exit = (uint8_t)ex; r.steps = st;
            if (ex != EX_HALT) memo_put(child, f->q, f->entry, &r);
            clock += st;
        } else {
            if (sp >= MAXLEV) { why = "depth"; break; }
            Frame* g = &stk[sp++];
            g->L = nl[child]; g->R = nr[child]; g->keyid = child; g->lev = (uint8_t)(f->lev - 1);
            g->which = f->entry; g->entry = f->entry; g->q = f->q; g->q0 = f->q; g->side0 = f->entry; g->steps = 0;
            brent_reset(g);
            continue;
        }
        /* Pass the result up the stack until a frame needs another crossing. */
        for (;;) {
            if (f->which) f->R = r.node; else f->L = r.node;
            f->steps += r.steps;
            int fin = -1;
            if (r.exit == EX_HALT) fin = EX_HALT;
            else {
                f->q = r.q2;
                if (r.exit == f->which) fin = r.exit;                 /* leaves the whole block on that side */
                else {
                    f->which ^= 1; f->entry = (r.exit == EX_RIGHT) ? 0 : 1;
                    uint8_t we = (uint8_t)(f->which << 1 | f->entry);
                    if (f->bvalid && f->bL == f->L && f->bR == f->R && f->bwe == we && f->bq == f->q) {
                        result = EX_CYCLE; cyc0 = f->bclock; cyc1 = clock; break;
                    }
                    if (++f->bcount >= f->bpow) {
                        f->bL = f->L; f->bR = f->R; f->bwe = we; f->bq = f->q; f->bclock = clock; f->bvalid = 1;
                        f->bcount = 0; f->bpow *= 2;
                    }
                    break;
                }
            }
            uint32_t node = mk(f->lev, f->L, f->R);
            if (sp == 1) {
                if (fin == EX_HALT) {            /* compact to the final tape, then count */
                    f->L = f->R = node; gc(); result = EX_HALT; ones = count_ones(stk[0].L); break;
                }
                if (f->lev + 1 >= MAXLEV) { why = "depth"; result = -2; left_root = fin; break; }
                uint32_t bl = blank_node(f->lev);
                if (fin == EX_RIGHT) { f->L = node; f->R = bl; f->which = 1; f->entry = 0; }
                else { f->L = bl; f->R = node; f->which = 0; f->entry = 1; origin += (__int128)B0 << f->lev; }
                f->lev++; f->steps = 0; brent_reset(f);
                break;
            }
            Res up; up.node = node; up.q2 = f->q; up.exit = (uint8_t)fin; up.steps = f->steps;
            if (fin != EX_HALT && f->keyid != NIL) memo_put(f->keyid, f->q0, f->side0, &up);
            sp--; f = &stk[sp - 1]; r = up;
        }
        if (result == -2) { result = -1; break; }
    }

    double secs = now_s() - t_begin;
    int level = sp ? stk[0].lev : 0;
    if (result == EX_HALT) {
        u128_str(clock, sbuf); u128_str(ones, obuf);
        printf("V\t%s\t%c\tHALT\t%s\t%s\n", table, startc[0], sbuf, obuf);
        why = "halt";
    } else if (result == EX_CYCLE) {
        clock = cyc1;
        u128_str(cyc0, sbuf); u128_str(cyc1, obuf);
        printf("V\t%s\t%c\tNH_CYCLER\t%s\t%s\n", table, startc[0], sbuf, obuf);
        why = "cycle";
    } else {
        u128_str(clock, sbuf);
        printf("V\t%s\t%c\tUNKNOWN\t%s\t%d\t0\n", table, startc[0], sbuf, level);
    }
    if (result < 0 && sp > 0 && nn + RESERVE <= ncap) {
        /* the exact configuration reached, so that a literal simulation to `steps` can be compared with it */
        u128 hp = 0; uint32_t root; __int128 rel;
        int q = stk[sp - 1].q;
        if (left_root == EX_LEFT || left_root == EX_RIGHT) {
            /*
             * At the depth limit the head has already left the root.
             * current_root() assumes it is about to enter one of the halves.
             */
            root = mk(stk[0].lev, stk[0].L, stk[0].R);
            rel = (left_root == EX_RIGHT ? (__int128)((u128)B0 << stk[0].lev) : (__int128)-1) - origin;
        } else {
            root = current_root(&hp);
            rel = (__int128)hp - origin;
        }
        sp = 1; stk[0].L = stk[0].R = root; stk[0].keyid = NIL; gc();
        u128_str(count_ones(stk[0].L), obuf);
        char hbuf[48]; u128_str(rel < 0 ? (u128)(-rel) : (u128)rel, hbuf);
        printf("# at_stop state=%c head=%s%s ones=%s\n", 'A' + q, rel < 0 ? "-" : "", hbuf, obuf);
    }
    u128_str(clock, sbuf);
    printf("# stop=%s steps=%s iters=%llu secs=%.3f nodes=%u gcs=%llu recentres=%llu level=%d block=%d offset=%d mem_mib=%ld\n",
           why, sbuf, (unsigned long long)iters, secs, nn, (unsigned long long)ngc, (unsigned long long)nrecenter, level, B0, off, mem_mib);
    return 0;
}
