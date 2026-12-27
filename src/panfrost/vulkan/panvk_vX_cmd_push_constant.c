/*
 * Copyright © 2024 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "util/u_atomic.h"
#include "util/u_debug.h"

#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_entrypoints.h"

/* The sysvals have 32-bit members: read through a plain uint64_t pointer, the
 * compiler may drop a store to one of them made in the same function. */
typedef uint64_t __attribute__((may_alias)) sysval_word;

static VkResult
prepare_push_uniforms(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_shader_variant *shader,
                      struct pan_ptr *push_uniforms, uint32_t repeat_count,
                      const sysval_word *sysvals)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   if (!shader->fau.total_count) {
      push_uniforms->cpu = NULL;
      push_uniforms->gpu = 0;
      return VK_SUCCESS;
   }

   *push_uniforms = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, shader->fau.total_count * sizeof(uint64_t) * repeat_count,
      sizeof(uint64_t));

   if (!push_uniforms->gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct panvk_common_sysvals_inner common_inner = {
      .printf_buffer_address = dev->printf.bo->addr.dev,
#if PAN_ARCH < 9
      .constant_data = panvk_priv_mem_dev_addr(shader->data_mem),
#endif
      .sparse_arena =
         kbase_sparse_arena.base >> 32 | kbase_sparse_arena.slice_size,
#if PAN_ARCH < 9
      .sparse_probe_bias = -(uint32_t)(panvk_desc_direct_base(dev) /
                                       PANVK_DESCRIPTOR_SIZE) - 1,
#endif
#if PAN_ARCH < 10
      .sampler_minmax = p_atomic_read(&dev->sampler_minmax),
#endif
   };
   const sysval_word *common = (const sysval_word *)&common_inner;

   uint64_t *push_consts = cmdbuf->state.push_constants.data;
   uint64_t *faus = push_uniforms->cpu;
   const struct pan_fau_layout *fau = &shader->info.fau;
   uint32_t w;

   for (uint32_t r = 0; r < repeat_count; r++) {
      /* Each repeat owns its own contiguous block of total_count slots. */
      uint64_t *repeat_faus = faus + r * shader->fau.total_count;
      uint32_t fau_idx = 0;

      common_inner.push_uniforms =
         push_uniforms->gpu + r * shader->fau.total_count * sizeof(uint64_t);

      /* After packing, the sysvals come first, followed by the user push
       * constants. The ordering is encoded shader side, so don't re-order
       * these loops. */
      BITSET_FOREACH_SET(w, shader->fau.used_sysvals, MAX_SYSVAL_FAUS) {
#if PAN_ARCH < 10
         if (w == sysval_fau_start(common, sampler_minmax) &&
             !common_inner.sampler_minmax)
            util_dynarray_append(&cmdbuf->minmax_sysvals,
                                 &repeat_faus[fau_idx]);
#endif
         if (w >= SYSVALS_COMMON_START && w < SYSVALS_COMMON_END)
            repeat_faus[fau_idx++] = common[w - SYSVALS_COMMON_START];
         else
            repeat_faus[fau_idx++] = sysvals[w];
      }

      BITSET_FOREACH_SET(w, shader->fau.used_push_consts, MAX_PUSH_CONST_FAUS)
         repeat_faus[fau_idx++] = push_consts[w];
      assert(fau_idx <= shader->fau.total_count);

      pan_fau_foreach_imm(fau, i) {
         bool hi = (i & 1) != 0;
         unsigned idx = i / 2;
         assert(fau_idx <= idx && idx < shader->fau.total_count);

         repeat_faus[idx] =
            (repeat_faus[idx] & ((uint64_t)UINT32_MAX << (32 * !hi))) |
            ((uint64_t)fau->words[i].constant << (32 * hi));
      }
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms, uint32_t repeat_count)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, repeat_count,
                                (uint64_t *)&cmdbuf->state.gfx.sysvals);
}

VkResult
panvk_per_arch(cmd_prepare_compute_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   struct pan_ptr *push_uniforms)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, 1,
                                (uint64_t *)&cmdbuf->state.compute.sysvals);
}

#if PAN_ARCH < 9
VkResult
panvk_per_arch(cmd_prepare_gs_push_uniforms)(
   struct panvk_cmd_buffer *cmdbuf, const struct panvk_shader_variant *shader,
   const struct panvk_compute_sysvals *sysvals, struct pan_ptr *push_uniforms)
{
   return prepare_push_uniforms(cmdbuf, shader, push_uniforms, 1,
                                (uint64_t *)sysvals);
}
#endif

static bool
panvk_push_cmp_enabled(void)
{
   static int cached = -1;
   int v = p_atomic_read_relaxed(&cached);

   if (v < 0) {
      v = debug_get_bool_option("PANVK_PUSH_CMP", true) ? 1 : 0;
      p_atomic_set(&cached, v);
   }

   return v != 0;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPushConstants2KHR)(
   VkCommandBuffer commandBuffer,
   const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   uint8_t *data =
      (uint8_t *)cmdbuf->state.push_constants.data + pPushConstantsInfo->offset;

   /* Perf review M2: avoid dirtying push uniforms (which allocates a new FAU
    * block and repacks sysvals) when the push-constant bytes are unchanged.
    * PANVK_PUSH_CMP=0 restores unconditional dirtying. */
   if (panvk_push_cmp_enabled() &&
       memcmp(data, pPushConstantsInfo->pValues, pPushConstantsInfo->size) == 0)
      return;

   if (pPushConstantsInfo->stageFlags &
       (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
        VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
        VK_SHADER_STAGE_GEOMETRY_BIT))
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT) {
      const struct panvk_shader_variant *fs =
         panvk_shader_only_variant(cmdbuf->state.gfx.fs.shader);

      /* Applications often push vertex constants with a range shared by both
       * stages. A new fragment FAU per draw costs about 350 GPU cycles on
       * Mali-G615, so only emit one if the FS reads these constants. Every FS
       * change marks FS_PUSH_UNIFORMS dirty. */
      if (!fs ||
          BITSET_TEST_RANGE(
             fs->fau.used_push_consts,
             pPushConstantsInfo->offset / FAU_WORD_SIZE,
             (pPushConstantsInfo->offset + pPushConstantsInfo->size - 1) /
                FAU_WORD_SIZE))
         gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
   }

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
      compute_state_set_dirty(cmdbuf, PUSH_UNIFORMS);

   memcpy(data, pPushConstantsInfo->pValues, pPushConstantsInfo->size);
}
