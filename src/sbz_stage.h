/* Page-locked staging memory for a call's small uploads (block tables), one slot
 * per call in flight, so a queued call never waits for an earlier one.
 *
 * A slot is free once the event recorded at the end of the call that used it has
 * completed (sbz_backend_ops record_slot / query_slot). sbz_stage_take hands out
 * the first free slot, so a caller that keeps d calls in flight uses d slots; it
 * waits for the oldest call only when all SBZ_STAGE_SLOTS are in flight. */
#ifndef SBZ_STAGE_H
#define SBZ_STAGE_H

#include "sbz_backend.h"

typedef struct sbz_stage_pool {
    uint8_t *mem[SBZ_STAGE_SLOTS];
    size_t cap[SBZ_STAGE_SLOTS];
    uint64_t taken[SBZ_STAGE_SLOTS]; /* `takes` when the slot was last handed out */
    uint64_t takes;
} sbz_stage_pool;

/* A slot with at least `bytes` bytes that no queued copy still reads. ev0: the
 * backend event of slot 0. On failure *slot is -1. */
static inline int sbz_stage_take(sbz_backend *be, sbz_stage_pool *p, int ev0, size_t bytes,
                                 int *slot)
{
    const size_t want = bytes ? bytes : 4u;
    int i, rc, pick = -1, oldest = 0;
    *slot = -1;
    for (i = 0; i < SBZ_STAGE_SLOTS; ++i) {
        if (!p->mem[i]) { /* slots fill from 0: none after this one is in use */
            if (pick < 0)
                pick = i;
            break;
        }
        rc = be->ops->query_slot(be, ev0 + i);
        if (rc == SBZ_OK) {
            if (p->cap[i] >= want) {
                pick = i;
                break;
            }
            if (pick < 0)
                pick = i; /* free but too small: grown below if none fits */
        } else if (rc != SBZ_ERR_BUSY) {
            return rc;
        }
        if (p->taken[i] < p->taken[oldest])
            oldest = i;
    }
    if (pick < 0) {
        pick = oldest;
        if ((rc = be->ops->sync_slot(be, ev0 + pick)) != SBZ_OK)
            return rc;
    }
    if (p->cap[pick] < want) {
        if (p->mem[pick])
            be->ops->host_free(be, p->mem[pick]);
        p->mem[pick] = NULL;
        p->cap[pick] = 0;
        rc = be->ops->host_alloc(be, want, (void **)&p->mem[pick]);
        if (rc != SBZ_OK)
            return rc;
        p->cap[pick] = want;
    }
    p->taken[pick] = ++p->takes;
    *slot = pick;
    return SBZ_OK;
}

/* Every queued call must be done. */
static inline void sbz_stage_free(sbz_backend *be, sbz_stage_pool *p)
{
    int i;
    for (i = 0; i < SBZ_STAGE_SLOTS; ++i) {
        if (p->mem[i])
            be->ops->host_free(be, p->mem[i]);
        p->mem[i] = NULL;
        p->cap[i] = 0;
    }
}

#endif /* SBZ_STAGE_H */
