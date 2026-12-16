/*
 * Standalone workers exit with status 2 on allocation failure. Libraries
 * loaded into Python must report errors through their ABI so the host
 * process stays alive.
 */
#ifndef BBSOLVER_CHECKED_ALLOC_H
#define BBSOLVER_CHECKED_ALLOC_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline size_t bb_bytes(size_t count, size_t width) {
    if (width && count > SIZE_MAX / width) {
        fputs("allocation exceeds the target address space\n", stderr);
        exit(2);
    }
    return count * width;
}

static inline void* bb_checked(void* data) {
    if (!data) {
        fputs("allocation failed. Use smaller limits or fewer workers\n", stderr);
        exit(2);
    }
    return data;
}

static inline void* bb_malloc(size_t count, size_t width) {
    return bb_checked(malloc(bb_bytes(count, width)));
}

static inline void* bb_calloc(size_t count, size_t width) {
    return bb_checked(calloc(bb_bytes(count, width), 1));
}

static inline void* bb_realloc(void* data, size_t count, size_t width) {
    return bb_checked(realloc(data, bb_bytes(count, width)));
}

#endif
