/*
 * Copyright © 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 *
 * Sparse resources on kbase: 64 KiB tiles are KBASE_IOCTL_MEM_ALIAS regions
 * at stable addresses inside one address range (the arena) per process.
 *
 * kbase refuses MAP_FIXED and places a SAME_VA region in the highest free gap
 * below the end of its zone. The arena is reserved right at that point, so a
 * hole punched in it is always the first gap kbase finds. An ordinary
 * mmap(NULL) starts its search far above, because KBASE_IOCTL_MEM_JIT_INIT
 * moved the end of the zone down.
 *
 * The arena has three slices of equal size. A resource lives at address A in
 * the first one and is mapped up to three times:
 *  READ     A              the address of the resource. An unbound tile shows
 *                          a tile of zeros.
 *  WRITE    A + slice      used by every store. An unbound tile shows a
 *                          scratch tile nobody reads, which drops the store.
 *  RESIDENT A + 2 * slice  never shows memory: a bound tile is a tile of
 *                          zeros, an unbound one a constant other than zero.
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

#define KBASE_SPARSE_TILE_SIZE    65536ull
#define KBASE_SPARSE_REGION_SIZE  (1ull << 20) /* region of a coarse range */

enum kbase_sparse_view {
   KBASE_SPARSE_READ,
   KBASE_SPARSE_WRITE,
   KBASE_SPARSE_RESIDENT,
   KBASE_SPARSE_VIEW_COUNT,
};

/* Shaders compare only the upper half of an address with the arena. */
#define KBASE_SPARSE_ARENA_ALIGN (1ull << 32)

/* Set once by the first kbase_sparse_dev_init() that succeeds and constant
 * from then on. Both are multiples of KBASE_SPARSE_ARENA_ALIGN. slice_size ==
 * 0: no arena. */
struct kbase_sparse_arena {
   uint64_t base;
   uint64_t slice_size;
};
extern struct kbase_sparse_arena kbase_sparse_arena;

/* Address for GPU stores to an address the application or the driver holds. */
static inline uint64_t
kbase_sparse_store_va(uint64_t va)
{
   return va - kbase_sparse_arena.base < kbase_sparse_arena.slice_size
             ? va + kbase_sparse_arena.slice_size
             : va;
}

/* One unit of a range inside a GPU-cached, COHERENT_LOCAL, unevictable kbase allocation.
 * handle is the start address of the allocation, 0 for "none". */
struct kbase_sparse_src {
   uint64_t handle;
   uint64_t offset_B;
};

struct kbase_sparse_range_info {
   uint64_t size;
   /* What is mapped as one piece: 4 KiB to 64 KiB, a power of two. The layouts
    * of v9 and older cut a tile of an image into such pieces. */
   uint32_t unit_B;
   uint8_t views; /* BITFIELD_BIT(enum kbase_sparse_view) */
   struct kbase_sparse_src unbound[KBASE_SPARSE_VIEW_COUNT];
   struct kbase_sparse_src resident; /* what a bound RESIDENT tile shows */
};

struct kbase_sparse_range {
   int fd;
   uint64_t va;
   uint32_t unit_count;
   /* Units per kbase region: 1, or KBASE_SPARSE_REGION_SIZE of them once the
    * process has KBASE_SPARSE_FINE_MAX regions. In the second case a flush
    * unmaps the neighbours of the changed units for a moment, and the caller
    * must make sure that the GPU is idle. */
   uint32_t region_units;
   struct kbase_sparse_range_info info;
   struct kbase_sparse_src *units;
   uint8_t *dirty; /* per region, BITFIELD_BIT(enum kbase_sparse_view) */
};

/* kbase chooses addresses itself, so no two kbase mappings of the process may
 * be created at the same time while a hole is open. kbase_mmap() is mmap()
 * under the lock that prevents it, for every kbase file descriptor. */
void kbase_va_lock(void);
void kbase_va_unlock(void);
void *kbase_mmap(void *addr, size_t size, int prot, int flags, int fd,
                 int64_t offset);

/* Prepare a kbase context whose zone end is below ordinary mappings. probe is
 * any valid alias source of the context, slice_max a power of two that limits
 * the arena, which the first call creates. Returns 0 or -errno. */
int kbase_sparse_dev_init(int fd, struct kbase_sparse_src probe,
                          uint64_t slice_max);

/* Everything starts unbound. Returns 0 or -errno. */
int kbase_sparse_range_init(struct kbase_sparse_range *range, int fd,
                            const struct kbase_sparse_range_info *info);

/* The GPU must be done with the range. */
void kbase_sparse_range_finish(struct kbase_sparse_range *range);

/* Record that size_B bytes at offset_B show src (handle 0: unbind). Offsets in
 * the range are multiples of its unit, those in src multiples of 4 KiB. */
void kbase_sparse_range_set(struct kbase_sparse_range *range,
                            uint64_t offset_B, uint64_t size_B,
                            struct kbase_sparse_src src);

/* Map what kbase_sparse_range_set() recorded. An error leaves units without a
 * mapping and any GPU access to them is fatal: the device is lost. */
int kbase_sparse_range_flush(struct kbase_sparse_range *range);

#if defined(__cplusplus)
}
#endif
