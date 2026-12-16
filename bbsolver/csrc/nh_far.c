/*
 * Search for a finite automata reduction (FAR) proving nonhalting.
 * Each TABLE START line specifies a binary machine with up to eight
 * states on a blank tape.
 *
 * In orientation L a DFA reads the cells left of the head from the far
 * end inward. Orientation R mirrors the tape. For each size from 1 to
 * Nmax we seek a DFA whose least predecessor-closed NFA on the other
 * half accepts all halts and rejects the blank start.
 *
 * The verdict format matches nh_decide. A successful search emits
 *
 *     V <table> <start> NH_FAR <orient> <N>
 *     F <delta> <T0 rows> <T1 rows> <accept>
 *
 * Otherwise it reports progress only with
 *
 *     V <table> <start> UNKNOWN 0 0 0
 *
 * For Q machine states, the NFA pairs DFA state q with machine state f
 * at index q*Q + f and uses N*Q as the halting sink. The 2N decimal
 * digits of delta follow d(0,0), d(0,1), d(1,0), ... in row order.
 * The transition rows and accepting set are hexadecimal bit masks.
 * See docs/deciders.md for the conditions checked by nh_certcheck and
 * nhcheck.py and the reason they imply nonhalting.
 *
 * Build and run with
 *
 *     gcc -O2 -fopenmp -o nh_far nh_far.c
 *     nh_far [-n Nmax] [-b nodes_per_search] [-t threads] < pairs.txt
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "checked_alloc.h"
#include <limits.h>
#include <errno.h>
#if defined(BBSOLVER_REQUIRE_OPENMP) && !defined(_OPENMP)
#error "OpenMP was requested but the compiler did not enable it"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct { int w[8][2], d[8][2], ns[8][2]; int Q; } TM;

static int parse_tm(const char* s, TM* tm) {
    int q = 0; const char* p = s;
    while (*p && *p != '\t' && *p != ' ' && *p != '\n' && *p != '\r') {
        if (q && *p++ != '_') return -1;
        if (q >= 8) return -1;
        for (int b = 0; b < 2; b++) {
            if (!p[0] || !p[1] || !p[2]) return -1;
            if (p[0] == '-' && p[1] == '-' && p[2] == '-') { tm->w[q][b] = 1; tm->d[q][b] = 1; tm->ns[q][b] = -1; }
            else {
                if ((p[0] != '0' && p[0] != '1') || (p[1] != 'L' && p[1] != 'R')) return -1;
                tm->w[q][b] = p[0] - '0'; tm->d[q][b] = (p[1] == 'R') ? 1 : -1;
                if (p[2] == 'Z') tm->ns[q][b] = -1;
                else if (p[2] >= 'A' && p[2] <= 'H') tm->ns[q][b] = p[2] - 'A';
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

typedef struct {
    const TM* tm; int N, Q, start; int64_t nodes, budget;
    int delta[10][2];
    uint64_t T[2][64], acc;
} Far;

/*
 * Compute the least NFA closed under the predecessor rules for the
 * defined entries of delta. Return 1 if it accepts the blank start.
 * Adding entries can only add accepting paths, so every completion
 * of this partial DFA then fails too.
 */
static int closure(Far* F) {
    const TM* tm = F->tm; int Q = F->Q, N = F->N, sink = N * Q, S = sink + 1;
    uint64_t (*T)[64] = F->T;
    memset(T, 0, sizeof(F->T));
    T[0][sink] = T[1][sink] = 1ULL << sink;
    for (int f = 0; f < Q; f++) for (int r = 0; r < 2; r++) {
        if (tm->ns[f][r] < 0) { for (int q = 0; q < N; q++) T[r][q * Q + f] |= 1ULL << sink; }
        else if (tm->d[f][r] > 0) {
            int w = tm->w[f][r], t = tm->ns[f][r];
            for (int q = 0; q < N; q++) if (F->delta[q][w] >= 0) T[r][q * Q + f] |= 1ULL << (F->delta[q][w] * Q + t);
        }
    }
    for (int changed = 1; changed; ) {
        changed = 0;
        for (int f = 0; f < Q; f++) for (int r = 0; r < 2; r++) {
            if (tm->ns[f][r] < 0 || tm->d[f][r] > 0) continue;
            int w = tm->w[f][r], t = tm->ns[f][r];
            for (int q = 0; q < N; q++) for (int b = 0; b < 2; b++) {
                if (F->delta[q][b] < 0) continue;
                uint64_t mid = T[b][q * Q + t], img = 0;
                while (mid) { int y = __builtin_ctzll(mid); mid &= mid - 1; img |= T[w][y]; }
                uint64_t* row = &T[r][F->delta[q][b] * Q + f];
                if (img & ~*row) { *row |= img; changed = 1; }
            }
        }
    }
    uint64_t acc = 1ULL << sink;
    for (int changed = 1; changed; ) {
        changed = 0;
        for (int x = 0; x < S; x++) if (!(acc >> x & 1) && (T[0][x] & acc)) { acc |= 1ULL << x; changed = 1; }
    }
    F->acc = acc;
    return (int)(acc >> (0 * Q + F->start) & 1);
}

/*
 * Number states in order of first appearance during depth-first search.
 * Slot 2q+b holds delta(q,b), with slot zero fixed to zero by blank padding.
 */
static int dfs(Far* F, int slot, int maxused) {
    if (++F->nodes > F->budget) return -1;
    int q = slot / 2, b = slot % 2;
    if (slot >= 2 * F->N) return 1;      /* The last closure rejected the start and the table is complete. */
    if (q > maxused) return 0;           /* Unreachable row q leaves a DFA covered at a smaller size. */
    int lim = maxused + 1 < F->N - 1 ? maxused + 1 : F->N - 1;
    for (int v = 0; v <= lim; v++) {
        F->delta[q][b] = v;
        if (!closure(F)) {
            int r = dfs(F, slot + 1, v > maxused ? v : maxused);
            if (r != 0) return r;
        }
    }
    F->delta[q][b] = -1;
    return 0;
}

static void mirror(const TM* a, TM* m) { *m = *a; for (int q = 0; q < a->Q; q++) for (int b = 0; b < 2; b++) m->d[q][b] = -a->d[q][b]; }

static int far_search(const TM* tm, int start, int Nmax, int64_t budget, char* out, size_t outsz, const char* tstr, int tlen) {
    for (int N = 1; N <= Nmax; N++) {
        if (N * tm->Q + 1 > 64) break;
        for (int orient = 0; orient < 2; orient++) {
            TM mt; Far F; memset(&F, 0, sizeof(F));
            if (orient) mirror(tm, &mt);
            F.tm = orient ? &mt : tm; F.N = N; F.Q = tm->Q; F.start = start; F.budget = budget;
            for (int q = 0; q < 10; q++) F.delta[q][0] = F.delta[q][1] = -1;
            F.delta[0][0] = 0;
            if (closure(&F)) continue;
            if (dfs(&F, 1, 0) == 1) {
                int S = N * tm->Q + 1; size_t n = 0;
                n += (size_t)snprintf(out + n, outsz - n, "V\t%.*s\t%c\tNH_FAR\t%c\t%d\nF\t", tlen, tstr, 'A' + start, orient ? 'R' : 'L', N);
                for (int q = 0; q < N; q++) n += (size_t)snprintf(out + n, outsz - n, "%d%d", F.delta[q][0], F.delta[q][1]);
                for (int b = 0; b < 2; b++) {
                    n += (size_t)snprintf(out + n, outsz - n, "\t");
                    for (int x = 0; x < S; x++) n += (size_t)snprintf(out + n, outsz - n, "%s%llx", x ? "," : "", (unsigned long long)F.T[b][x]);
                }
                snprintf(out + n, outsz - n, "\t%llx\n", (unsigned long long)F.acc);
                return 1;
            }
        }
    }
    snprintf(out, outsz, "V\t%.*s\t%c\tUNKNOWN\t0\t0\t0\n", tlen, tstr, 'A' + start);
    return 0;
}

static int64_t limit_arg(const char* text, int64_t maximum) {
    char* end;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (errno || end == text || *end || value < 0 || value > maximum) {
        fprintf(stderr, "invalid numeric limit %.64s\n", text);
        exit(2);
    }
    return (int64_t)value;
}

int main(int argc, char** argv) {
    int Nmax = 5, nt = 1; int64_t budget = 200000;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-n") && i + 1 < argc) Nmax = (int)limit_arg(argv[++i], INT_MAX);
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) budget = limit_arg(argv[++i], INT64_MAX - 1);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) nt = (int)limit_arg(argv[++i], INT_MAX);
        else { fprintf(stderr, "usage: nh_far [-n Nmax] [-b nodes] [-t threads] < pairs\n"); return 2; }
    }
    if (Nmax > 9) Nmax = 9;
    if (nt < 1) { fputs("threads must be positive\n", stderr); return 2; }
#ifdef _OPENMP
    omp_set_num_threads(nt);
#endif
    enum { CHUNK = 512, OSZ = 8192 };
    char (*lines)[160] = bb_malloc(CHUNK, sizeof(char[160]));
    char (*outs)[OSZ] = bb_malloc(CHUNK, sizeof(char[OSZ]));
    for (;;) {
        int n = 0;
        while (n < CHUNK && fgets(lines[n], 160, stdin)) { if (lines[n][0] != '#' && lines[n][0] != '\n') n++; }
        if (!n) break;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int i = 0; i < n; i++) {
            TM tm; char* ln = lines[i]; int tlen = (int)strcspn(ln, "\t \r\n");
            const char* p = ln + tlen; while (*p == ' ' || *p == '\t') p++;
            outs[i][0] = 0;
            if (parse_tm(ln, &tm) <= 0 || tm.Q > 8 || *p < 'A' || *p >= 'A' + tm.Q) { snprintf(outs[i], OSZ, "E\tbad line: %.*s\n", tlen, ln); continue; }
            far_search(&tm, *p - 'A', Nmax, budget, outs[i], OSZ, ln, tlen);
        }
        for (int i = 0; i < n; i++) fputs(outs[i], stdout);
        fflush(stdout);
    }
    return 0;
}
