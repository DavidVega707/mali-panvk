/*
 * Copyright © 2026 Collabora, Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "util/log.h"
#include "util/macros.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/vma.h"

#include "drm-uapi/mali_kbase_ioctl.h"

#include "kbase_sparse.h"

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

#define TILE KBASE_SPARSE_TILE_SIZE
#define PAGE 4096u /* kbase_sparse_dev_init() checks it */

/* Largest and smallest slice that is tried. Three slices must fit below the
 * end of the zone together with everything else the driver allocates. */
#define SLICE_MIN (4ull << 30)

/* A process has 65530 mappings by default, shared with everything else in it,
 * and each region costs about 5 KiB of kernel memory. */
#define KBASE_SPARSE_FINE_MAX 16384

/* A hole that is not recovered by then is not coming back. */
#define SWAP_TIMEOUT_NS 200000000ll

struct kbase_sparse_arena kbase_sparse_arena;

static simple_mtx_t va_mtx = SIMPLE_MTX_INITIALIZER;
static struct util_vma_heap arena_heap;
static uint32_t fine_regions;

void
kbase_va_lock(void)
{
   simple_mtx_lock(&va_mtx);
}

void
kbase_va_unlock(void)
{
   simple_mtx_unlock(&va_mtx);
}

void *
kbase_mmap(void *addr, size_t size, int prot, int flags, int fd,
           int64_t offset)
{
   simple_mtx_lock(&va_mtx);
   void *p = mmap(addr, size, prot, flags, fd, offset);
   const int err = errno;
   simple_mtx_unlock(&va_mtx);
   errno = err;
   return p;
}

/* Take [va, va + size) out of kbase's search if it is still free. */
static bool
reserve(uint64_t va, uint64_t size)
{
   void *p = mmap((void *)(uintptr_t)va, size, PROT_NONE,
                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE |
                     MAP_FIXED_NOREPLACE,
                  -1, 0);

   if (p == MAP_FAILED)
      return false;
   if ((uintptr_t)p == va)
      return true;

   munmap(p, size); /* before Linux 4.17 the flag is only a hint */
   return false;
}

/* Create an alias region that is mapped by the next mmap(). */
static uint64_t
alias_cookie(int fd, const struct base_mem_aliasing_info *ai, uint32_t nents,
             uint64_t stride_B)
{
   union kbase_ioctl_mem_alias req = {
      .in = {
         /* CPU_WR is not allowed on alias regions. */
         .flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
                  BASE_MEM_PROT_CPU_RD | BASE_MEM_COHERENT_LOCAL,
         .stride = stride_B / 4096,
         .nents = nents,
         .aliasing_info = (uintptr_t)ai,
      },
   };

   return ioctl(fd, KBASE_IOCTL_MEM_ALIAS, &req) ? 0 : req.out.gpu_va;
}

static void *
alias_map(int fd, const struct base_mem_aliasing_info *ai, uint32_t nents,
          uint64_t stride_B)
{
   const uint64_t cookie = alias_cookie(fd, ai, nents, stride_B);
   if (!cookie)
      return MAP_FAILED;

   void *p = mmap(NULL, nents * stride_B, PROT_READ, MAP_SHARED, fd, cookie);
   if (p == MAP_FAILED) {
      const int err = errno;
      struct kbase_ioctl_mem_free req = {.gpu_addr = cookie};
      ioctl(fd, KBASE_IOCTL_MEM_FREE, &req);
      errno = err;
   }
   return p;
}

static struct base_mem_aliasing_info
src_ai(struct kbase_sparse_src src, uint32_t size_B)
{
   return (struct base_mem_aliasing_info){
      .handle = src.handle,
      .offset = src.offset_B / PAGE,
      .length = size_B / PAGE,
   };
}

/* Reserve free space that ends at end, as much as possible at once: a gap can
 * be gigabytes, above an executable for example. */
static void
close_gap(uint64_t end)
{
   for (uint64_t size = 4ull << 30; size >= PAGE; size /= 2) {
      if (end > size && reserve(end - size, size))
         return;
   }
}

/* Replace the mapping at va, which the caller owns. The hole is open for the
 * time of one munmap() and one mmap(). */
static int
swap(int fd, uint64_t va, const struct base_mem_aliasing_info *ai,
     uint32_t nents, uint32_t unit_B)
{
   const uint64_t size = (uint64_t)nents * unit_B;
   const int64_t deadline = os_time_get_nano() + SWAP_TIMEOUT_NS;
   bool own = true;

   do {
      if (!own && !(own = reserve(va, size))) {
         /* Somebody else holds the hole. Never unmap a foreign mapping. */
         usleep(100);
         continue;
      }

      const uint64_t cookie = alias_cookie(fd, ai, nents, unit_B);
      if (!cookie)
         return -errno; /* nothing changed yet */

      munmap((void *)(uintptr_t)va, size);
      void *p = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, cookie);
      if ((uintptr_t)p == va)
         return 0;

      const int err = errno;
      own = reserve(va, size);
      if (p == MAP_FAILED) {
         struct kbase_ioctl_mem_free req = {.gpu_addr = cookie};
         ioctl(fd, KBASE_IOCTL_MEM_FREE, &req);
         return -err;
      }

      munmap(p, size);
      /* A gap above the arena opened: kbase would find it first every time. */
      if ((uintptr_t)p > va)
         close_gap((uintptr_t)p + size);
   } while (os_time_get_nano() < deadline);

   mesa_loge("kbase: sparse region at 0x%" PRIx64 " was not recovered", va);
   return -ENODEV;
}

static int
arena_create(int fd, const struct base_mem_aliasing_info *ai, uint64_t slice_max)
{
   /* Only one tile is backed; the mapping says where kbase would put
    * something of this size. Some kernels refuse regions larger than RAM, so
    * ask for less than the arena and extend it downwards. */
   const uint64_t probe_size = 3ull << 30;
   void *p = alias_map(fd, ai, 1, probe_size);
   if (p == MAP_FAILED)
      return -errno;
   munmap(p, probe_size);

   /* The tile at the top stays reserved. What is above it may be less than a
    * tile, which cannot be closed: a hole next to it would be larger than a
    * tile, and kbase uses the upper end of a hole. */
   const uint64_t top =
      ((uintptr_t)p + probe_size - TILE) & ~(KBASE_SPARSE_ARENA_ALIGN - 1);
   for (uint64_t slice = slice_max; slice >= SLICE_MIN; slice /= 2) {
      /* Executables are in this part of the address space: look below them. */
      for (uint64_t end = top; end > 3 * slice; end -= KBASE_SPARSE_ARENA_ALIGN) {
         const uint64_t base = end - 3 * slice;

         if (!reserve(base, 3 * slice + TILE))
            continue;

         util_vma_heap_init(&arena_heap, base, slice);
         kbase_sparse_arena.base = base;
         p_atomic_set(&kbase_sparse_arena.slice_size, slice);
         mesa_logi("kbase: sparse arena at 0x%" PRIx64 ", 3 x %" PRIu64 " MiB",
                   base, slice >> 20);
         return 0;
      }
   }
   return -ENOMEM;
}

int
kbase_sparse_dev_init(int fd, struct kbase_sparse_src probe, uint64_t slice_max)
{
   const struct base_mem_aliasing_info ai = src_ai(probe, TILE);
   const struct base_mem_aliasing_info page = src_ai(probe, PAGE);
   int ret = 0;

   if (sysconf(_SC_PAGESIZE) != PAGE)
      return -ENOTSUP;

   kbase_va_lock();

   /* The arena must be below where other threads get their mappings. */
   void *other = mmap(NULL, TILE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   void *own = alias_map(fd, &ai, 1, TILE);
   if (other == MAP_FAILED || own == MAP_FAILED)
      ret = -errno;
   else if ((uintptr_t)other < (uintptr_t)own + (32ull << 30))
      ret = -ENOTSUP;
   if (other != MAP_FAILED)
      munmap(other, TILE);
   if (own != MAP_FAILED)
      munmap(own, TILE);

   if (!ret && !kbase_sparse_arena.slice_size)
      ret = arena_create(fd, &ai, slice_max);

   /* Close the gaps this context prefers to a hole in the arena. The smallest
    * hole is one page. */
   for (unsigned i = 0; !ret; i++) {
      void *p = alias_map(fd, &page, 1, PAGE);
      if (p == MAP_FAILED) {
         ret = -errno;
         break;
      }
      munmap(p, PAGE);
      if ((uintptr_t)p < kbase_sparse_arena.base)
         break;
      close_gap((uintptr_t)p + PAGE);
      if (i == 1000)
         ret = -EBUSY;
   }

   kbase_va_unlock();
   return ret;
}

static uint32_t
region_count(const struct kbase_sparse_range *range)
{
   return DIV_ROUND_UP(range->unit_count, range->region_units);
}

/* Caller holds va_mtx. */
static int
map_region(struct kbase_sparse_range *range, uint32_t region,
           enum kbase_sparse_view view)
{
   struct base_mem_aliasing_info ai[KBASE_SPARSE_REGION_SIZE / PAGE];
   const uint32_t unit_B = range->info.unit_B;
   const uint32_t first = region * range->region_units;
   const uint32_t count = MIN2(range->region_units, range->unit_count - first);

   for (uint32_t i = 0; i < count; i++) {
      const struct kbase_sparse_src *unit = &range->units[first + i];

      ai[i] = src_ai(!unit->handle ? range->info.unbound[view]
                     : view == KBASE_SPARSE_RESIDENT ? range->info.resident
                                                     : *unit,
                     unit_B);
   }

   return swap(range->fd,
               range->va + view * kbase_sparse_arena.slice_size +
                  (uint64_t)first * unit_B,
               ai, count, unit_B);
}

int
kbase_sparse_range_init(struct kbase_sparse_range *range, int fd,
                        const struct kbase_sparse_range_info *info)
{
   const uint64_t size = align64(info->size, TILE);
   const uint64_t unit_count = size / info->unit_B;

   *range = (struct kbase_sparse_range){.fd = fd, .info = *info};
   if (!size || size > kbase_sparse_arena.slice_size)
      return -ENOMEM;

   range->unit_count = unit_count;
   range->units = calloc(unit_count, sizeof(*range->units));
   range->dirty = calloc(unit_count, 1);
   if (!range->units || !range->dirty) {
      free(range->units);
      free(range->dirty);
      return -ENOMEM;
   }

   kbase_va_lock();
   range->va = util_vma_heap_alloc(&arena_heap, size, TILE);
   const uint64_t fine = unit_count * util_bitcount(info->views);
   range->region_units = fine_regions + fine <= KBASE_SPARSE_FINE_MAX
                            ? 1
                            : KBASE_SPARSE_REGION_SIZE / info->unit_B;
   if (range->va && range->region_units == 1)
      fine_regions += fine;
   kbase_va_unlock();

   if (!range->va) {
      free(range->units);
      free(range->dirty);
      return -ENOMEM;
   }

   memset(range->dirty, info->views, region_count(range));
   const int ret = kbase_sparse_range_flush(range);
   if (ret)
      kbase_sparse_range_finish(range);
   return ret;
}

void
kbase_sparse_range_finish(struct kbase_sparse_range *range)
{
   const uint64_t size = (uint64_t)range->unit_count * range->info.unit_B;

   if (!range->va)
      return;

   kbase_va_lock();
   u_foreach_bit(view, range->info.views) {
      /* Unlike a kbase mapping this one can replace the old ones at once. */
      void *va = (void *)(uintptr_t)(range->va +
                                     view * kbase_sparse_arena.slice_size);
      if (mmap(va, size, PROT_NONE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1,
               0) == MAP_FAILED)
         mesa_loge("kbase: cannot reserve a sparse range again: %s",
                   strerror(errno));
   }
   util_vma_heap_free(&arena_heap, range->va, size);
   if (range->region_units == 1)
      fine_regions -= range->unit_count * util_bitcount(range->info.views);
   kbase_va_unlock();

   free(range->units);
   free(range->dirty);
   range->va = 0;
}

void
kbase_sparse_range_set(struct kbase_sparse_range *range, uint64_t offset_B,
                       uint64_t size_B, struct kbase_sparse_src src)
{
   const uint32_t unit_B = range->info.unit_B;
   const uint32_t first = offset_B / unit_B;
   const uint32_t end =
      MIN2(DIV_ROUND_UP(offset_B + size_B, unit_B), range->unit_count);

   for (uint32_t i = first; i < end; i++) {
      struct kbase_sparse_src *unit = &range->units[i];
      const bool was_bound = unit->handle != 0;

      if (unit->handle != src.handle ||
          (src.handle && unit->offset_B != src.offset_B)) {
         uint8_t views = BITFIELD_BIT(KBASE_SPARSE_READ) |
                         BITFIELD_BIT(KBASE_SPARSE_WRITE);
         if (was_bound != (src.handle != 0))
            views |= BITFIELD_BIT(KBASE_SPARSE_RESIDENT);

         *unit = src;
         range->dirty[i / range->region_units] |= views & range->info.views;
      }
      src.offset_B += unit_B;
   }
}

int
kbase_sparse_range_flush(struct kbase_sparse_range *range)
{
   const uint32_t count = region_count(range);
   int ret = 0;

   for (uint32_t r = 0; r < count && !ret; r++) {
      if (!range->dirty[r])
         continue;

      /* Taken per region: other threads allocate memory meanwhile. */
      kbase_va_lock();
      u_foreach_bit(view, range->dirty[r]) {
         ret = map_region(range, r, view);
         if (ret)
            break;
      }
      kbase_va_unlock();
      range->dirty[r] = 0;
   }
   return ret;
}
