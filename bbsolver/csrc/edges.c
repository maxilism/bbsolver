/* Advance within the closed interval [lo, hi]. Python handles new edges,
   the boundary read and all scoring. The caller supplies a one-cell margin. */
#include <stdint.h>

typedef struct {
    const int32_t *rules;
    uint8_t *tape;
    int32_t states, symbols, size;
    int32_t cursor[6]; /* q, h, t, lo, hi, budget */
} Walk;

#ifdef _WIN32
__declspec(dllexport)
#endif
int32_t bb_walk_edge(Walk *walk) {
    if (!walk) return -1;
    const int32_t *rules = walk->rules;
    uint8_t *tape = walk->tape;
    int32_t states = walk->states, symbols = walk->symbols, size = walk->size;
    int32_t *cursor = walk->cursor;
    int32_t lo = cursor[3], hi = cursor[4], budget = cursor[5];
    if (!rules || !tape || size < 3 || states < 1 || states > 256 ||
        symbols < 2 || symbols > 10 || lo < 1 || hi >= size - 1 ||
        hi < lo || cursor[2] < 0 || cursor[2] > budget) return -1;
    int32_t q = cursor[0], h = cursor[1], t = cursor[2];
    while (h >= lo && h <= hi && t < budget && q != -1) {
        if ((uint32_t)q >= (uint32_t)states || tape[h] >= symbols) return -1;
        const int32_t *op = rules + 3 * (q * symbols + tape[h]);
        int32_t write = op[0], direction = op[1], next = op[2];
        if (next == -2) break;
        if ((direction != 1 && direction != -1) || (uint32_t)write >= (uint32_t)symbols ||
            next < -1 || next >= states) return -1;
        tape[h] = (uint8_t)write;
        h += direction;
        q = next;
        ++t;
    }
    cursor[0] = q;
    cursor[1] = h;
    cursor[2] = t;
    return 0;
}
