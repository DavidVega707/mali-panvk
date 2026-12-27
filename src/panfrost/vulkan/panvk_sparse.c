/*
 * Copyright © 2026 PanVK kbase-android contributors
 * SPDX-License-Identifier: MIT
 */

#include <errno.h>
#include <string.h>

#include "panvk_device.h"
#include "panvk_device_memory.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_priv_bo.h"
#include "panvk_sparse.h"

#include "kmod/kbase_kmod.h"

#include "util/hash_table.h"

#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_log.h"

#define TILE KBASE_SPARSE_TILE_SIZE
#define DESC_SIZE 32

enum {
   TILE_ZERO,   /* unbound tiles for loads, bound tiles for probes */
   TILE_SINK,   /* unbound tiles for stores */
   TILE_ABSENT, /* unbound tiles for probes */
   TILE_COUNT,
};

/* A byte that gives a red channel other than zero, and no NaN, in every format
 * the probe descriptors use: UNORM8, UNORM16, FLOAT32, BC1 and BC3. */
#define ABSENT_BYTE 0x6a

#define PROBE_TABLE_OFFSET (TILE_COUNT * TILE)

void
panvk_sparse_ctx_init(struct panvk_device *dev)
{
   simple_mtx_init(&dev->sparse.lock, mtx_plain);
   u_rwlock_init(&dev->sparse.gate);
}

void
panvk_sparse_ctx_finish(struct panvk_device *dev)
{
   if (dev->sparse.bo) {
      util_idalloc_fini(&dev->sparse.probe_ids);
      panvk_priv_bo_unref(dev->sparse.bo);
   }
   u_rwlock_destroy(&dev->sparse.gate);
   simple_mtx_destroy(&dev->sparse.lock);
}

/* Caller holds dev->sparse.lock. */
static VkResult
ensure_bo(struct panvk_device *dev)
{
   if (dev->sparse.bo)
      return VK_SUCCESS;

   struct panvk_priv_bo *bo;
   VkResult result = panvk_priv_bo_create(
      dev, PROBE_TABLE_OFFSET + PANVK_SPARSE_PROBE_COUNT * DESC_SIZE,
      panvk_device_adjust_bo_flags(dev, 0), VK_SYSTEM_ALLOCATION_SCOPE_DEVICE,
      "sparse", &bo);
   if (result != VK_SUCCESS)
      return result;

   /* The kmod layer cleared the rest. A null descriptor is all zeros. */
   memset((char *)bo->addr.host + TILE_ABSENT * TILE, ABSENT_BYTE, TILE);
   util_idalloc_init(&dev->sparse.probe_ids, 256);
   util_idalloc_alloc(&dev->sparse.probe_ids); /* the null descriptor */
   dev->sparse.bo = bo;
   return VK_SUCCESS;
}

VkResult
panvk_sparse_range_create(struct panvk_device *dev, uint64_t size,
                          uint32_t unit_B, bool residency,
                          struct panvk_sparse_range **out)
{
   simple_mtx_lock(&dev->sparse.lock);
   VkResult result = ensure_bo(dev);
   simple_mtx_unlock(&dev->sparse.lock);
   if (result != VK_SUCCESS)
      return result;

   struct panvk_sparse_range *range = vk_zalloc(
      &dev->vk.alloc, sizeof(*range), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!range)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct kbase_sparse_range_info info = {
      .size = size,
      .unit_B = unit_B,
      .views = BITFIELD_BIT(KBASE_SPARSE_READ) |
               BITFIELD_BIT(KBASE_SPARSE_WRITE) |
               BITFIELD_BIT(KBASE_SPARSE_RESIDENT),
   };
   struct pan_kmod_bo *tiles = dev->sparse.bo->bo;

   /* Without residency nothing may touch an unbound tile. Keep such an access
    * away from the zeros everybody else reads. */
   int ret = kbase_kmod_bo_sparse_src(
      tiles, (residency ? TILE_ZERO : TILE_SINK) * TILE, TILE,
      &info.unbound[KBASE_SPARSE_READ]);

   ret = ret ? ret
             : kbase_kmod_bo_sparse_src(tiles, TILE_SINK * TILE, TILE,
                                        &info.unbound[KBASE_SPARSE_WRITE]);
   ret = ret ? ret
             : kbase_kmod_bo_sparse_src(tiles, TILE_ABSENT * TILE, TILE,
                                        &info.unbound[KBASE_SPARSE_RESIDENT]);
   ret = ret ? ret
             : kbase_kmod_bo_sparse_src(tiles, TILE_ZERO * TILE, TILE,
                                        &info.resident);
   ret = ret ? ret
             : kbase_sparse_range_init(&range->kbase, dev->kmod.dev->fd, &info);
   if (!ret && range->kbase.region_units > 1 && !dev->sparse.wait_gpu_idle) {
      kbase_sparse_range_finish(&range->kbase);
      ret = -ENOMEM;
   }
   if (ret) {
      result = panvk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                            "sparse range of %" PRIu64 " bytes: %s", size,
                            strerror(-ret));
      goto err_free;
   }

   *out = range;
   return VK_SUCCESS;

err_free:
   vk_free(&dev->vk.alloc, range);
   return result;
}

void
panvk_sparse_range_destroy(struct panvk_device *dev,
                           struct panvk_sparse_range *range)
{
   if (!range)
      return;

   kbase_sparse_range_finish(&range->kbase);
   vk_free(&dev->vk.alloc, range);
}

int
panvk_sparse_range_bind(struct panvk_sparse_range *range,
                        const VkSparseMemoryBind *bind)
{
   VK_FROM_HANDLE(panvk_device_memory, mem, bind->memory);
   struct kbase_sparse_src src = {0};

   if (mem) {
      int ret = kbase_kmod_bo_sparse_src(mem->bo, bind->memoryOffset,
                                         align64(bind->size,
                                                 range->kbase.info.unit_B),
                                         &src);
      if (ret)
         return ret;
   }

   kbase_sparse_range_set(&range->kbase, bind->resourceOffset, bind->size, src);
   return 0;
}

int
panvk_sparse_range_flush(struct panvk_device *dev,
                         struct panvk_sparse_range *range)
{
   if (range->kbase.region_units == 1)
      return kbase_sparse_range_flush(&range->kbase);

   int ret = -EIO;
   u_rwlock_wrlock(&dev->sparse.gate);
   if (dev->sparse.wait_gpu_idle(dev) == VK_SUCCESS)
      ret = kbase_sparse_range_flush(&range->kbase);
   u_rwlock_wrunlock(&dev->sparse.gate);
   return ret;
}

/* Decoded texels are allocated for this many tiles of raw blocks at once. */
#define BC_CHUNK_TILES 16

/* Memory of the decoded texels of the tile at mem_offset, n tiles of them.
 * VK_NULL_HANDLE on failure. */
static VkDeviceMemory
get_bc_tiles(struct panvk_device *dev, struct panvk_device_memory *mem,
             VkFormat format, uint64_t mem_offset, uint32_t n,
             uint64_t *offset_out)
{
   const uint64_t tile = mem_offset / TILE;
   const uint64_t key = (tile / BC_CHUNK_TILES) << 32 |
                        vk_format_srgb_to_linear(format);
   struct panvk_device_memory *texels = NULL;

   simple_mtx_lock(&dev->sparse.lock);
   if (!mem->bc_texels)
      mem->bc_texels = _mesa_hash_table_u64_create(NULL);
   if (mem->bc_texels)
      texels = _mesa_hash_table_u64_search(mem->bc_texels, key);
   if (mem->bc_texels && !texels) {
      const VkMemoryAllocateInfo info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = (uint64_t)BC_CHUNK_TILES * n * TILE,
         .memoryTypeIndex = 0, /* the type of sparse memory */
      };
      VkDeviceMemory handle;

      if (panvk_AllocateMemory(panvk_device_to_handle(dev), &info, NULL,
                               &handle) == VK_SUCCESS) {
         texels = panvk_device_memory_from_handle(handle);
         _mesa_hash_table_u64_insert(mem->bc_texels, key, texels);
      }
   }
   simple_mtx_unlock(&dev->sparse.lock);

   *offset_out = (tile % BC_CHUNK_TILES) * n * TILE;
   return texels ? panvk_device_memory_to_handle(texels) : VK_NULL_HANDLE;
}

void
panvk_sparse_free_bc(struct panvk_device *dev, struct panvk_device_memory *mem)
{
   if (!mem->bc_texels)
      return;

   hash_table_u64_foreach(mem->bc_texels, entry)
      panvk_FreeMemory(panvk_device_to_handle(dev),
                       panvk_device_memory_to_handle(entry.data), NULL);
   _mesa_hash_table_u64_destroy(mem->bc_texels);
   mem->bc_texels = NULL;
}

int
panvk_sparse_bind_bc(struct panvk_device *dev, struct panvk_image *image,
                     const VkSparseMemoryBind *bind)
{
   VK_FROM_HANDLE(panvk_device_memory, mem, bind->memory);
   struct panvk_image *shadow = panvk_image_from_handle(image->bc_shadow);
   const struct pan_image_layout *raw = &image->planes[0].plane.layout;
   const struct pan_image_layout *dec = &shadow->planes[0].plane.layout;
   const VkExtent3D raw_px =
      panvk_get_sparse_block_desc(VK_IMAGE_TYPE_2D, image->vk.format).extent;
   const VkExtent3D dec_px =
      panvk_get_sparse_block_desc(VK_IMAGE_TYPE_2D, shadow->vk.format).extent;
   const uint32_t raw_unit = image->sparse.range->kbase.info.unit_B;
   const uint32_t dec_unit = shadow->sparse.range->kbase.info.unit_B;
   /* Units of texels per unit of blocks. A unit has the width of a tile. */
   const uint32_t nx = raw_px.width / dec_px.width;
   const uint32_t ny =
      raw_px.height * raw_unit / (dec_px.height * dec_unit);
   const uint32_t dec_size = nx * ny * dec_unit;
   /* Tiles of texels per tile of blocks. */
   const uint32_t n = dec_size / raw_unit;

   for (uint64_t done = 0; done < bind->size; done += raw_unit) {
      const uint64_t offset = bind->resourceOffset + done;
      const uint64_t layer = offset / raw->array_stride_B;
      const uint64_t in_layer = offset % raw->array_stride_B;
      VkSparseMemoryBind out = {.size = dec_unit};
      uint64_t texels_offset = 0;
      uint32_t level = 0;

      if (layer >= image->vk.array_layers)
         break;
      while (level + 1 < image->vk.mip_levels &&
             raw->slices[level + 1].offset_B <= in_layer)
         level++;

      if (mem) {
         const uint64_t mem_offset = bind->memoryOffset + done;

         out.memory = get_bc_tiles(dev, mem, image->vk.format, mem_offset, n,
                                   &texels_offset);
         if (!out.memory)
            return -ENOMEM;
         texels_offset += mem_offset % TILE / raw_unit * dec_size;
      }

      /* Every level starts at a tile, so the mip tail needs nothing else. */
      const struct pan_image_slice_layout *rs = &raw->slices[level];
      const struct pan_image_slice_layout *ds = &dec->slices[level];
      const uint64_t raw_index = (in_layer - rs->offset_B) / raw_unit;
      const uint32_t raw_w = rs->tiled_or_linear.row_stride_B / raw_unit;
      const uint32_t dec_w = ds->tiled_or_linear.row_stride_B / dec_unit;
      const uint32_t dec_h = ds->size_B / ds->tiled_or_linear.row_stride_B;
      const uint32_t x0 = raw_index % raw_w * nx;
      const uint32_t y0 = raw_index / raw_w * ny;

      for (uint32_t y = 0; y < ny && y0 + y < dec_h; y++) {
         for (uint32_t x = 0; x < nx && x0 + x < dec_w; x++) {
            out.resourceOffset = layer * dec->array_stride_B + ds->offset_B +
                                 (y0 + y) * ds->tiled_or_linear.row_stride_B +
                                 (uint64_t)(x0 + x) * dec_unit;
            out.memoryOffset =
               mem ? texels_offset + (uint64_t)(y * nx + x) * dec_unit : 0;

            int ret = panvk_sparse_range_bind(shadow->sparse.range, &out);
            if (ret)
               return ret;
         }
      }
   }
   return 0;
}

uint64_t
panvk_sparse_probe_table(struct panvk_device *dev)
{
   simple_mtx_lock(&dev->sparse.lock);
   const bool ok = ensure_bo(dev) == VK_SUCCESS;
   simple_mtx_unlock(&dev->sparse.lock);

   return ok ? dev->sparse.bo->addr.dev + PROBE_TABLE_OFFSET : 0;
}

uint32_t
panvk_sparse_probe_add(struct panvk_device *dev, const void *desc)
{
   uint32_t index = 0;

   simple_mtx_lock(&dev->sparse.lock);
   if (ensure_bo(dev) == VK_SUCCESS) {
      index = util_idalloc_alloc(&dev->sparse.probe_ids);
      if (index >= PANVK_SPARSE_PROBE_COUNT) {
         util_idalloc_free(&dev->sparse.probe_ids, index);
         index = 0;
      }
   }
   if (index)
      memcpy((char *)dev->sparse.bo->addr.host + PROBE_TABLE_OFFSET +
                index * DESC_SIZE,
             desc, DESC_SIZE);
   simple_mtx_unlock(&dev->sparse.lock);

   return index;
}

void
panvk_sparse_probe_remove(struct panvk_device *dev, uint32_t index)
{
   if (!index)
      return;

   simple_mtx_lock(&dev->sparse.lock);
   util_idalloc_free(&dev->sparse.probe_ids, index);
   simple_mtx_unlock(&dev->sparse.lock);
}
