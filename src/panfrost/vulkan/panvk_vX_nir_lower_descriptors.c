/*
 * Copyright © 2021 Collabora Ltd.
 * Copyright © 2019-2026 Google LLC
 * Copyright © 2026 Arm Ltd.
 *
 * Also derived from anv_pipeline.c which is
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>

#include "panvk_device.h"
#include "panvk_image.h"
#include "panvk_sampler.h"
#include "panvk_shader.h"
#include "panvk_v7_knobs.h"

#include "vk_format.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_ycbcr_conversion.h"

#include "util/bitset.h"
#include "util/u_dynarray.h"
#include "pan_nir.h"

#if PAN_ARCH >= 9
#define VALHALL_RESOURCE_TABLE_IDX 62
#endif

struct panvk_subdesc_info {
   VkDescriptorType type;
   uint8_t plane;
};

#define IMPLICIT_SUBDESC_TYPE (VkDescriptorType)-1
#define NO_SUBDESC (struct panvk_subdesc_info){ \
   .type = IMPLICIT_SUBDESC_TYPE, \
}
#define TEX_SUBDESC(__plane) (struct panvk_subdesc_info){ \
   .type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, \
   .plane = __plane, \
}
#define SAMPLER_SUBDESC(__plane) (struct panvk_subdesc_info){ \
   .type = VK_DESCRIPTOR_TYPE_SAMPLER, \
   .plane = __plane, \
}

static inline struct panvk_subdesc_info
get_tex_subdesc_info(VkDescriptorType type, uint8_t plane)
{
   return (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      ? TEX_SUBDESC(plane) : NO_SUBDESC;
}

static inline struct panvk_subdesc_info
get_sampler_subdesc_info(VkDescriptorType type, uint8_t plane)
{
   return (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      ? SAMPLER_SUBDESC(plane) : NO_SUBDESC;
}

static inline uint32_t
get_subdesc_idx(const struct panvk_descriptor_set_binding_layout *layout,
                uint32_t element, struct panvk_subdesc_info subdesc)
{
   if (layout->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return 0;

   uint32_t subdesc_idx = 0;
   if (layout->immutable_samplers) {
      if (subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
         const struct panvk_sampler *sampler =
            layout->immutable_samplers[element];
         const uint32_t tex_desc_count =
            panvk_image_get_tex_count(PAN_ARCH, sampler->vk.format);
         subdesc_idx =
            tex_desc_count + MIN2(sampler->desc_count - 1, subdesc.plane);
      } else if (subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
         subdesc_idx = MIN2(subdesc.plane, layout->textures_per_desc - 1);
   } else {
      subdesc_idx = subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLER;
   }
   return subdesc_idx;
}

struct lower_desc_map {
   /* The index of the map serves as the table offset, the value of the
    * entry is a COPY_DESC_HANDLE() encoding the source set, and the
    * index of the descriptor in the set. */
   uint32_t *map;

   /* Number of entries in the map array. */
   uint32_t count;
};

struct lower_desc_info {
   uint32_t used_set_mask;
#if PAN_ARCH < 9
   struct lower_desc_map dyn_ubos;
   struct lower_desc_map dyn_ssbos;
   struct lower_desc_map others[PANVK_BIFROST_DESC_TABLE_COUNT];
#else
   uint32_t dummy_sampler_handle;
   uint32_t dyn_bufs_start;
   struct lower_desc_map dyn_bufs;
   uint32_t num_varying_attr_descs;
   bool sparse_probes;
#endif
};

struct lower_desc_ctx {
   mesa_shader_stage stage;
   const struct panvk_descriptor_set_layout *set_layouts[MAX_SETS];
   struct lower_desc_info desc_info;
   struct hash_table_u64 *ht;
   bool add_bounds_checks;
   bool null_descriptor_support;
   nir_address_format ubo_addr_format;
   nir_address_format ssbo_addr_format;
#if PAN_ARCH < 9
   /* PANVK_DIRECT_TEX/SAMPLER (jm-v7 050). */
   uint32_t direct_mask;
#endif
};

static nir_address_format
addr_format_for_desc_type(nir_descriptor_type desc_type,
                          const struct lower_desc_ctx *ctx)
{
   switch (desc_type) {
   case nir_descriptor_type_uniform_buffer:
      return ctx->ubo_addr_format;

   case nir_descriptor_type_storage_buffer:
      return ctx->ssbo_addr_format;

   default:
      UNREACHABLE("Unsupported descriptor type");
   }
}

static const struct panvk_descriptor_set_layout *
get_set_layout(uint32_t set, const struct lower_desc_ctx *ctx)
{
   return ctx->set_layouts[set];
}

static const struct panvk_descriptor_set_binding_layout *
get_binding_layout(uint32_t set, uint32_t binding,
                   const struct lower_desc_ctx *ctx)
{
   return &get_set_layout(set, ctx)->bindings[binding];
}

struct desc_id {
   union {
      struct {
         uint32_t binding;
         uint32_t set : 4;
         uint32_t sampler_subdesc : 1;
         uint32_t pad : 27;
      };
      uint64_t ht_key;
   };
};

#if PAN_ARCH < 9
static enum panvk_bifrost_desc_table_type
desc_type_to_table_type(
   const struct panvk_descriptor_set_binding_layout *binding_layout,
   bool sampler_subdesc)
{
   switch (binding_layout->type) {
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return sampler_subdesc ? PANVK_BIFROST_DESC_TABLE_SAMPLER
                             : PANVK_BIFROST_DESC_TABLE_TEXTURE;
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return PANVK_BIFROST_DESC_TABLE_TEXTURE;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return PANVK_BIFROST_DESC_TABLE_SAMPLER;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      return PANVK_BIFROST_DESC_TABLE_IMG;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return PANVK_BIFROST_DESC_TABLE_UBO;
   default:
      return PANVK_BIFROST_DESC_TABLE_INVALID;
   }
}
#endif

static uint32_t
shader_desc_idx(uint32_t set, uint32_t binding,
                struct panvk_subdesc_info subdesc, uint32_t element,
                const struct lower_desc_ctx *ctx)
{
   const struct panvk_descriptor_set_layout *set_layout =
      get_set_layout(set, ctx);
   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];

   /* On Valhall, all non-dynamic descriptors are accessed directly through
    * their set. The vertex attribute table always comes first, so we always
    * offset user sets by one if we're dealing with a vertex shader. */
   if (PAN_ARCH >= 9 && !vk_descriptor_type_is_dynamic(bind_layout->type)) {
      uint32_t subdesc_idx = get_subdesc_idx(bind_layout, element, subdesc);
      return pan_res_handle(set + 1, bind_layout->desc_idx + subdesc_idx);
   }

   /* On Bifrost, the SSBO descriptors are read directly from the set, and so
    * are the bindless (update-after-bind and mutable) ones. */
   if (PAN_ARCH < 9 && (bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                        panvk_binding_is_bindless(bind_layout)))
      return bind_layout->desc_idx;

   struct desc_id src = {
      .set = set,
      .sampler_subdesc = subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLER,
      .binding = binding,
   };
   uint32_t *entry =
      _mesa_hash_table_u64_search(ctx->ht, src.ht_key);

   assert(entry);

   const struct lower_desc_map *map;

#if PAN_ARCH < 9
   uint32_t table = PANVK_BIFROST_DESC_TABLE_INVALID;
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
      map = &ctx->desc_info.dyn_ubos;
   } else if (bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
      map = &ctx->desc_info.dyn_ssbos;
   } else {
      table = desc_type_to_table_type(bind_layout, src.sampler_subdesc);
      assert(table < PANVK_BIFROST_DESC_TABLE_COUNT);

      /* For some reason, GCC thinks the initialization above will lead to an
       * OOB array access on ctx->desc_info.others[table] even though it
       * clearly gets overwritten above. This gets rid of the warning.
       */
      if (table >= PANVK_BIFROST_DESC_TABLE_COUNT)
         return 0;

      map = &ctx->desc_info.others[table];
   }
#else
   map = &ctx->desc_info.dyn_bufs;
#endif

   assert(entry >= map->map && entry < map->map + map->count);

   uint32_t idx = entry - map->map;

#if PAN_ARCH < 9
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
      /* Adjust the destination index for all dynamic UBOs, which are laid out
       * just after the regular UBOs in the UBO table.
       */
      idx += ctx->desc_info.others[PANVK_BIFROST_DESC_TABLE_UBO].count;
   } else if (table == PANVK_BIFROST_DESC_TABLE_IMG) {
      /* Images go after attributes in the attribute table. */
      idx += ctx->stage == MESA_SHADER_VERTEX ? MAX_VS_ATTRIBS : 0;
   }

   if (subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
      /* the Cb/Cr planes share the same sampler, so in a 3 plane arrangement
       * the number of planes can exceed the number of samplers */
      idx += MIN2(subdesc.plane, bind_layout->samplers_per_desc - 1);
   } else if (subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) {
      assert(subdesc.plane < bind_layout->textures_per_desc);
      idx += subdesc.plane;
   }
#else
   /* Dynamic buffers are pushed directly in the resource tables, after all
    * sets. */
   idx = pan_res_handle(0, ctx->desc_info.dyn_bufs_start + idx);
#endif

   return idx;
}

static nir_address_format
addr_format_for_type(VkDescriptorType type, const struct lower_desc_ctx *ctx)
{
   /* Mutable must imply that both formats are the same. */
   assert(type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT || ctx->ubo_addr_format == ctx->ssbo_addr_format);

   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT:
      return ctx->ubo_addr_format;

   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return ctx->ssbo_addr_format;

   default:
      UNREACHABLE("Unsupported descriptor type");
      return ~0;
   }
}

#if PAN_ARCH < 9
static uint32_t
shader_ssbo_table(nir_builder *b, unsigned set, unsigned binding,
                  const struct lower_desc_ctx *ctx)
{
   const struct panvk_descriptor_set_layout *set_layout =
      get_set_layout(set, ctx);
   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];

   assert(bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
          bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
          bind_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT);
   bool is_dyn = bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;

   if (!is_dyn)
      return PANVK_DESC_TABLE_USER + set;

   switch (b->shader->info.stage) {
   case MESA_SHADER_COMPUTE:
      return PANVK_DESC_TABLE_CS_DYN_SSBOS;
   case MESA_SHADER_VERTEX:
      return PANVK_DESC_TABLE_VS_DYN_SSBOS;
   case MESA_SHADER_FRAGMENT:
      return PANVK_DESC_TABLE_FS_DYN_SSBOS;
   default:
      assert(!"Invalid stage");
      return ~0;
   }
}
#endif

/** Build a Vulkan resource index
 *
 * A "resource index" is the term used by our SPIR-V parser and the relevant
 * NIR intrinsics for a reference into a descriptor set.  It acts much like a
 * deref in NIR except that it accesses opaque descriptors instead of memory.
 *
 * Coming out of SPIR-V, both the resource indices (in the form of
 * vulkan_resource_[re]index intrinsics) and the memory derefs (in the form
 * of nir_deref_instr) use the same vector component/bit size.  The meaning
 * of those values for memory derefs (nir_deref_instr) is given by the
 * nir_address_format associated with the descriptor type.  For resource
 * indices, it's an entirely internal to panvk encoding which describes, in
 * some sense, the address of the descriptor.  Thanks to the NIR/SPIR-V rules,
 * it must be packed into the same size SSA values as a memory address.  For
 * this reason, the actual encoding may depend both on the address format for
 * memory derefs and the descriptor address format.
 *
 * The load_vulkan_descriptor intrinsic exists to provide a transition point
 * between these two forms of derefs: descriptor and memory.
 */
static nir_def *
build_res_index(nir_builder *b, uint32_t set, uint32_t binding,
                nir_def *array_index, nir_address_format addr_format,
                const struct lower_desc_ctx *ctx)
{
   const struct panvk_descriptor_set_layout *set_layout =
      get_set_layout(set, ctx);
   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];
   /* note: IUB uses desc_count to represent the size, not arrays. */
   uint32_t array_size =
      bind_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
         ? 1
         : bind_layout->desc_count;
   /* A mutable binding takes the format of the access (jm-v7 050: v6/v7
    * mutable bindings hold no UBOs, the UBO and SSBO formats differ). */
   nir_address_format addr_fmt =
      bind_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT
         ? addr_format
         : addr_format_for_type(bind_layout->type, ctx);
   uint32_t desc_idx = shader_desc_idx(set, binding, NO_SUBDESC, 0, ctx);

   switch (addr_fmt) {
#if PAN_ARCH < 9
   case nir_address_format_32bit_index_offset: {
      const uint32_t packed_desc_idx_array_size =
         (array_size - 1) << 16 | desc_idx;

      return nir_vec2(b, nir_imm_int(b, packed_desc_idx_array_size),
                      array_index);
   }

   case nir_address_format_64bit_bounded_global:
   case nir_address_format_64bit_global_32bit_offset: {
      unsigned desc_table = shader_ssbo_table(b, set, binding, ctx);

      return nir_vec4(b, nir_imm_int(b, desc_table),
                      nir_imm_int(b, desc_idx), array_index,
                      nir_imm_int(b, array_size - 1));
   }
#else
   case nir_address_format_vec2_index_32bit_offset:
      return nir_vec3(b, nir_imm_int(b, desc_idx), array_index,
                      nir_imm_int(b, array_size - 1));
#endif

   default:
      UNREACHABLE("Unsupported descriptor type");
   }
}

/** Adjust a Vulkan resource index
 *
 * This is the equivalent of nir_deref_type_ptr_as_array for resource indices.
 * For array descriptors, it allows us to adjust the array index.  Thanks to
 * variable pointers, we cannot always fold this re-index operation into the
 * vulkan_resource_index intrinsic and we have to do it based on nothing but
 * the address format.
 */
static nir_def *
build_res_reindex(nir_builder *b, nir_def *orig, nir_def *delta,
                  nir_address_format addr_format)
{
   switch (addr_format) {
#if PAN_ARCH < 9
   case nir_address_format_32bit_index_offset:
      return nir_vec2(b, nir_channel(b, orig, 0),
                      nir_iadd(b, nir_channel(b, orig, 1), delta));

   case nir_address_format_64bit_bounded_global:
   case nir_address_format_64bit_global_32bit_offset:
      return nir_vec4(b, nir_channel(b, orig, 0), nir_channel(b, orig, 1),
                      nir_iadd(b, nir_channel(b, orig, 2), delta),
                      nir_imm_int(b, 3));
#else
   case nir_address_format_vec2_index_32bit_offset:
      return nir_vec3(b, nir_channel(b, orig, 0),
                      nir_iadd(b, nir_channel(b, orig, 1), delta),
                      nir_channel(b, orig, 2));
#endif

   default:
      UNREACHABLE("Unhandled address format");
   }
}

/** Convert a Vulkan resource index into a buffer address
 *
 * In some cases, this does a  memory load from the descriptor set and, in
 * others, it simply converts from one form to another.
 *
 * See build_res_index for details about each resource index format.
 */
static nir_def *
build_buffer_addr_for_res_index(nir_builder *b, nir_def *res_index,
                                nir_address_format addr_format,
                                const struct lower_desc_ctx *ctx)
{
   switch (addr_format) {
#if PAN_ARCH < 9
   case nir_address_format_32bit_index_offset: {
      nir_def *packed = nir_channel(b, res_index, 0);
      nir_def *array_index = nir_channel(b, res_index, 1);
      nir_def *first_desc_index = nir_extract_u16(b, packed, nir_imm_int(b, 0));
      nir_def *array_max = nir_extract_u16(b, packed, nir_imm_int(b, 1));

      if (ctx->add_bounds_checks)
         array_index = nir_umin(b, array_index, array_max);

      return nir_vec2(b, nir_iadd(b, first_desc_index, array_index),
                      nir_imm_int(b, 0));
   }

   case nir_address_format_64bit_bounded_global:
   case nir_address_format_64bit_global_32bit_offset: {
      nir_def *desc_table_index = nir_channel(b, res_index, 0);
      nir_def *first_desc_index = nir_channel(b, res_index, 1);
      nir_def *array_index = nir_channel(b, res_index, 2);
      nir_def *array_max = nir_channel(b, res_index, 3);

      if (ctx->add_bounds_checks)
         array_index = nir_umin(b, array_index, array_max);

      nir_def *desc_offset = nir_imul_imm(
         b, nir_iadd(b, array_index, first_desc_index), PANVK_DESCRIPTOR_SIZE);

      nir_def *base_addr =
         b->shader->info.stage == MESA_SHADER_COMPUTE
            ? load_sysval_entry(b, compute, 64, desc.sets, desc_table_index)
            : load_sysval_entry(b, graphics, 64, desc.sets, desc_table_index);

      nir_def *desc_addr = nir_iadd(b, base_addr, nir_u2u64(b, desc_offset));
      nir_def *desc = nir_load_global(b, 4, 32, desc_addr,
                                      .align_mul = PANVK_DESCRIPTOR_SIZE);

      /* The offset in the descriptor is guaranteed to be zero when it's
       * written into the descriptor set.  This lets us avoid some unnecessary
       * adds.
       */
      return nir_vec4(b, nir_channel(b, desc, 0), nir_channel(b, desc, 1),
                      nir_channel(b, desc, 2), nir_imm_int(b, 0));
   }
#else
   case nir_address_format_vec2_index_32bit_offset: {
      nir_def *first_desc_index = nir_channel(b, res_index, 0);
      nir_def *array_index = nir_channel(b, res_index, 1);
      nir_def *array_max = nir_channel(b, res_index, 2);

      if (ctx->add_bounds_checks)
         array_index = nir_umin(b, array_index, array_max);

      return nir_vec3(b, first_desc_index, array_index, nir_imm_int(b, 0));
   }
#endif

   default:
      UNREACHABLE("Unhandled address format");
   }
}

static bool
lower_res_intrinsic(nir_builder *b, nir_intrinsic_instr *intrin,
                    const struct lower_desc_ctx *ctx)
{
   b->cursor = nir_before_instr(&intrin->instr);

   const nir_descriptor_type desc_type = nir_intrinsic_desc_type(intrin);
   nir_address_format addr_format = addr_format_for_desc_type(desc_type, ctx);

   nir_def *res;
   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
      res = build_res_index(b, nir_intrinsic_desc_set(intrin),
                            nir_intrinsic_binding(intrin), intrin->src[0].ssa,
                            addr_format, ctx);
      break;

   case nir_intrinsic_vulkan_resource_reindex:
      res = build_res_reindex(b, intrin->src[0].ssa, intrin->src[1].ssa,
                              addr_format);
      break;

   case nir_intrinsic_load_vulkan_descriptor:
      res = build_buffer_addr_for_res_index(b, intrin->src[0].ssa, addr_format,
                                            ctx);
      break;

   default:
      UNREACHABLE("Unhandled resource intrinsic");
   }

   assert(intrin->def.bit_size == res->bit_size);
   assert(intrin->def.num_components == res->num_components);
   nir_def_replace(&intrin->def, res);

   return true;
}

static void
get_resource_deref_binding(nir_deref_instr *deref, uint32_t *set,
                           uint32_t *binding, uint32_t *index_imm,
                           nir_def **index_ssa, uint32_t *max_idx)
{
   *index_imm = 0;
   *max_idx = 0;
   *index_ssa = NULL;

   if (deref->deref_type == nir_deref_type_array) {
      if (nir_src_is_const(deref->arr.index)) {
         *index_imm = nir_src_as_uint(deref->arr.index);
         *max_idx = *index_imm;
      } else {
         *index_ssa = deref->arr.index.ssa;

         /* Zero means variable array. The minus one should give us UINT32_MAX,
          * which matches what we want. */
         *max_idx = ((uint32_t)glsl_array_size(nir_deref_instr_parent(deref)->type)) - 1;
      }

      deref = nir_deref_instr_parent(deref);
   }

   assert(deref->deref_type == nir_deref_type_var);
   nir_variable *var = deref->var;

   *set = var->data.descriptor_set;
   *binding = var->data.binding;
}

#if PAN_ARCH < 9
static bool
panvk_v7_desc_reorder(void)
{
   return panvk_v7_knob_desc_reorder();
}
#endif

static nir_def *
load_resource_deref_desc(nir_builder *b, nir_deref_instr *deref,
                         VkDescriptorType subdesc_type, unsigned desc_offset,
                         unsigned num_components, unsigned bit_size,
                         const struct lower_desc_ctx *ctx)
{
   uint32_t set, binding, index_imm, max_idx;
   nir_def *index_ssa;
   get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                              &max_idx);

   const struct panvk_descriptor_set_layout *set_layout =
      get_set_layout(set, ctx);
   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];
   struct panvk_subdesc_info subdesc =
      subdesc_type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
         ? get_tex_subdesc_info(bind_layout->type, 0)
         : subdesc_type == VK_DESCRIPTOR_TYPE_SAMPLER
            ? get_sampler_subdesc_info(bind_layout->type, 0)
            : NO_SUBDESC;

   unsigned subdesc_idx = get_subdesc_idx(bind_layout, index_imm, subdesc);

   assert(index_ssa == NULL || index_imm == 0);
#if PAN_ARCH < 9
   const bool const_index = index_ssa == NULL;
#endif
   if (index_ssa == NULL)
      index_ssa = nir_imm_int(b, index_imm);

   unsigned desc_stride = panvk_get_desc_stride(bind_layout);
   nir_def *set_offset =
      nir_imul_imm(b,
                   nir_iadd_imm(b, nir_imul_imm(b, index_ssa, desc_stride),
                                bind_layout->desc_idx + subdesc_idx),
                   PANVK_DESCRIPTOR_SIZE);

   set_offset = nir_iadd_imm(b, set_offset, desc_offset);

#if PAN_ARCH < 9
   nir_def *set_base_addr =
      b->shader->info.stage == MESA_SHADER_COMPUTE
         ? load_sysval_entry(b, compute, 64, desc.sets, nir_imm_int(b, set))
         : load_sysval_entry(b, graphics, 64, desc.sets, nir_imm_int(b, set));

   unsigned desc_align = 1 << (ffs(PANVK_DESCRIPTOR_SIZE + desc_offset) - 1);

   /* jm-v7 086: descriptor set memory does not change while a shader runs,
    * so a load at a constant offset (a descriptor of a bound set, valid even
    * when hoisted) can be CSE'd and hoisted. Without this every
    * robustImageAccess2 image access (jm-v7 048) and every textureSize /
    * imageSize re-read the descriptor from memory, one more clause each
    * (PanProbe robust_image_access2 bench: 16 loads, +199 instructions,
    * 75 vs 28 clauses). Dynamic indices stay pinned: a hoisted load could
    * leave the array. PANVK_V7_DESC_REORDER=0 restores the old loads.
    */
   enum gl_access_qualifier access = 0;
   if (const_index && panvk_v7_desc_reorder())
      access = ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER;

   return nir_load_global(b, num_components, bit_size,
                          nir_iadd(b, set_base_addr, nir_u2u64(b, set_offset)),
                          .align_mul = desc_align, .access = access);
#else
   /* note that user sets start from index 1 */
   return nir_load_ubo(
      b, num_components, bit_size,
      pan_nir_res_handle(b, VALHALL_RESOURCE_TABLE_IDX, set + 1, NULL),
      set_offset, .range = ~0u, .align_mul = PANVK_DESCRIPTOR_SIZE,
      .align_offset = desc_offset);
#endif
}

#if PAN_ARCH < 9
static nir_def *
load_tex_size(nir_builder *b, nir_deref_instr *deref, enum glsl_sampler_dim dim,
              bool is_array, const struct lower_desc_ctx *ctx)
{
   nir_def *loaded_size;
   if (dim == GLSL_SAMPLER_DIM_BUF) {
      assert(PAN_ARCH < 9);
      nir_def *stride_size = load_resource_deref_desc(
         b, deref, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 8, 2, 32, ctx);
      loaded_size = nir_idiv(b, nir_channel(b, stride_size, 1),
                             nir_channel(b, stride_size, 0));
   } else {
      nir_def *tex_w_h = load_resource_deref_desc(
         b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, 2, 16, ctx);
      nir_def *tex_depth_or_layer_count = load_resource_deref_desc(
         b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         dim == GLSL_SAMPLER_DIM_3D ? 28 : 24, 1, 16, ctx);

      nir_def *tex_sz =
         is_array && dim == GLSL_SAMPLER_DIM_1D
            ? nir_vec2(b, nir_channel(b, tex_w_h, 0), tex_depth_or_layer_count)
            : nir_vec3(b, nir_channel(b, tex_w_h, 0),
                       nir_channel(b, tex_w_h, 1), tex_depth_or_layer_count);

      tex_sz = nir_pad_vector_imm_int(b, tex_sz, 0, 4);

      /* The sizes are provided as 16-bit values with 1 subtracted so
       * convert to 32-bit and add 1.
       */
      loaded_size = nir_iadd_imm(b, nir_u2u32(b, tex_sz), 1);
   }

   /* Bifrost null descriptors are a 1x1 image (panvk_device::null_descs),
    * so a query through one reports that image, not zero.
    */

   return loaded_size;
}

static nir_def *
load_img_size(nir_builder *b, nir_deref_instr *deref, enum glsl_sampler_dim dim,
              bool is_array, const struct lower_desc_ctx *ctx)
{
   if (dim == GLSL_SAMPLER_DIM_BUF) {
      nir_def *stride_size = load_resource_deref_desc(
         b, deref, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 8, 2, 32, ctx);
      return nir_idiv(b, nir_channel(b, stride_size, 1),
                      nir_channel(b, stride_size, 0));
   } else {
      nir_def *tex_sz = load_resource_deref_desc(
         b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 18, 3, 16, ctx);

      if (is_array && dim == GLSL_SAMPLER_DIM_CUBE)
         tex_sz =
            nir_vector_insert_imm(b, tex_sz,
                                     nir_udiv_imm(b, nir_channel(b, tex_sz, 2),
                                                     6),
                                     2);

      if (is_array && dim == GLSL_SAMPLER_DIM_1D)
         tex_sz =
            nir_vec2(b, nir_channel(b, tex_sz, 0), nir_channel(b, tex_sz, 2));

      tex_sz = nir_pad_vector_imm_int(b, tex_sz, 0, 4);

      /* The sizes are provided as 16-bit values with 1 subtracted so
       * convert to 32-bit and add 1.
       */
      tex_sz = nir_iadd_imm(b, nir_u2u32(b, tex_sz), 1);

      if (is_array && dim == GLSL_SAMPLER_DIM_MS) {
         /* log2(sample_count) is placed into bits 7..9 of the pixel
          * stride (see prepare_attr_buf_descs) which is stored at
          * offset 8 in the attribute descriptor buffer
          */
         nir_def *sample_count = load_resource_deref_desc(
            b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8, 1, 32, ctx);
         sample_count = nir_iand_imm(b, nir_ushr_imm(b, sample_count, 7),
                                     BITFIELD_MASK(3));
         /* the Z value was lowered by the number of samples so that
          * we could make the multisampled array look like a 3D texture
          * Undo that here so we get the correct size
          */
         nir_def *z_val = nir_channel(b, tex_sz, 2);
         z_val = nir_ushr(b, z_val, sample_count);
         tex_sz = nir_vector_insert_imm(b, tex_sz, z_val, 2);
      }
      return tex_sz;
   }
}

static nir_def *
load_tex_levels(nir_builder *b, nir_deref_instr *deref,
                enum glsl_sampler_dim dim, const struct lower_desc_ctx *ctx)
{
   assert(dim != GLSL_SAMPLER_DIM_BUF);

   /* LOD count is stored in word2[16:21] and has a minus(1) modifier. */
   nir_def *tex_word2 = load_resource_deref_desc(
      b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8, 1, 32, ctx);
   nir_def *lod_count = nir_iand_imm(b, nir_ushr_imm(b, tex_word2, 16), 0x1f);
   nir_def *loaded_levels = nir_iadd_imm(b, lod_count, 1);

   /* Bifrost null descriptors are a 1x1 image (panvk_device::null_descs),
    * so a query through one reports that image, not zero.
    */

   return loaded_levels;
}

static nir_def *
load_tex_samples(nir_builder *b, nir_deref_instr *deref,
                 enum glsl_sampler_dim dim, const struct lower_desc_ctx *ctx)
{
   assert(dim != GLSL_SAMPLER_DIM_BUF);

   /* Sample count is stored in word3[13:25], and has a log2 modifier. */
   nir_def *tex_word3 = load_resource_deref_desc(
      b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 12, 1, 32, ctx);
   nir_def *sample_count = nir_iand_imm(b, nir_ushr_imm(b, tex_word3, 13), 0x7);
   nir_def *loaded_samples = nir_ishl(b, nir_imm_int(b, 1), sample_count);

   /* Bifrost null descriptors are a 1x1 image (panvk_device::null_descs),
    * so a query through one reports that image, not zero.
    */

   return loaded_samples;
}

static nir_def *
load_img_samples(nir_builder *b, nir_deref_instr *deref,
                 enum glsl_sampler_dim dim, const struct lower_desc_ctx *ctx)
{
   assert(PAN_ARCH < 9);

   assert(dim != GLSL_SAMPLER_DIM_BUF);

   /* log2(sample_count) is placed into bits 7..9 of the pixel
    * stride (see prepare_attr_buf_descs) which is stored at
    * offset 8 in the attribute descriptor buffer
    */
   nir_def *one = nir_imm_int(b, 1);
   nir_def *sample_count = load_resource_deref_desc(
      b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8, 1, 32, ctx);

   sample_count = nir_iand_imm(b, nir_ushr_imm(b, sample_count, 7),
                               BITFIELD_MASK(3));
   return nir_ishl(b, one, sample_count);
}

/* Bindless descriptors on v6/v7 (jm-v7 050), see panvk_binding_is_bindless().
 */
static bool
is_bindless_deref(nir_deref_instr *deref, const struct lower_desc_ctx *ctx)
{
   uint32_t set, binding, index_imm, max_idx;
   nir_def *index_ssa;
   get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                              &max_idx);
   return panvk_binding_is_bindless(get_binding_layout(set, binding, ctx));
}

#define load_desc_sysval_entry(__b, __bitsz, __name, __idx)                   \
   ((__b)->shader->info.stage == MESA_SHADER_COMPUTE                         \
       ? load_sysval_entry(__b, compute, __bitsz, __name, __idx)             \
       : load_sysval_entry(__b, graphics, __bitsz, __name, __idx))

#define load_desc_sysval(__b, __bitsz, __name)                                \
   ((__b)->shader->info.stage == MESA_SHADER_COMPUTE                         \
       ? load_sysval(__b, compute, __bitsz, __name)                          \
       : load_sysval(__b, graphics, __bitsz, __name))

/* Index of a texture or sampler in the direct table: the set's first
 * descriptor relative to the direct base, plus the descriptor index in the
 * set (the set memory stride, not the copy table one).
 */
static nir_def *
build_direct_index(nir_builder *b, nir_deref_instr *deref,
                   struct panvk_subdesc_info subdesc,
                   const struct lower_desc_ctx *ctx)
{
   uint32_t set, binding, index_imm, max_idx;
   nir_def *index_ssa;
   get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                              &max_idx);

   const struct panvk_descriptor_set_binding_layout *bind_layout =
      get_binding_layout(set, binding, ctx);
   uint32_t stride = panvk_get_desc_stride(bind_layout);
   uint32_t first = bind_layout->desc_idx +
                    get_subdesc_idx(bind_layout, index_imm, subdesc) + index_imm * stride;

   nir_def *idx = nir_iadd_imm(
      b, load_desc_sysval_entry(b, 32, desc.direct_idx, nir_imm_int(b, set)),
      first);
   if (index_ssa != NULL)
      idx = nir_iadd(b, idx, nir_imul_imm(b, index_ssa, stride));

   return idx;
}

struct bindless_texel {
   nir_def *addr;
   nir_def *fmt;
   nir_def *in_bounds;
};

static nir_def *
load_bindless_desc(nir_builder *b, nir_deref_instr *deref, unsigned offset,
                   const struct lower_desc_ctx *ctx)
{
   return load_resource_deref_desc(b, deref, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                   offset, 4, 32, ctx);
}

/* MALI_ATTRIBUTE_BUFFER::pointer, shr(6) in bits 6..55. */
static nir_def *
bindless_desc_pointer(nir_builder *b, nir_def *words)
{
   return nir_pack_64_2x32_split(
      b, nir_iand_imm(b, nir_channel(b, words, 0), ~BITFIELD_MASK(6)),
      nir_iand_imm(b, nir_channel(b, words, 1), BITFIELD_MASK(24)));
}

/* Texel buffer: {ATTRIBUTE_BUFFER, ATTRIBUTE, pad}, see
 * pan_buffer_texture_emit(). */
static void
build_bindless_buf_texel(nir_builder *b, nir_deref_instr *deref, nir_def *x,
                         const struct lower_desc_ctx *ctx,
                         struct bindless_texel *t)
{
   nir_def *buf = load_bindless_desc(b, deref, 0, ctx);
   nir_def *attr = load_bindless_desc(b, deref, 16, ctx);
   nir_def *base = bindless_desc_pointer(b, buf);
   nir_def *stride = nir_channel(b, buf, 2);
   nir_def *size = nir_channel(b, buf, 3);
   nir_def *offset = nir_channel(b, attr, 1);

   nir_def *width;
   if (panvk_v7_knob_texel_width()) {
      /* jm-v7 116: the element count, written by write_buffer_view_desc()
       * into the descriptor's first pad word (0 for null and unwritten
       * descriptors). Saves the Bifrost software udiv on every access.
       */
      width = nir_channel(b, attr, 2);
   } else {
      nir_def *avail = nir_bcsel(b, nir_uge(b, size, offset),
                                 nir_isub(b, size, offset), nir_imm_int(b, 0));
      width = nir_udiv(b, avail, nir_umax(b, stride, nir_imm_int(b, 1)));
   }

   t->fmt = nir_ushr_imm(b, nir_channel(b, attr, 0), 10);
   t->in_bounds = nir_ult(b, x, width);
   t->addr = nir_iadd(b, base,
                      nir_u2u64(b, nir_iadd(b, offset, nir_imul(b, x, stride))));
}

/* Spread the 4 low bits of v to the even bits. */
static nir_def *
spread4(nir_builder *b, nir_def *v)
{
   nir_def *r = nir_iand_imm(b, v, 1);
   for (unsigned i = 1; i < 4; i++)
      r = nir_ior(b, r, nir_ishl_imm(b, nir_iand_imm(b, v, 1 << i), i));
   return r;
}

/* Storage image: {ATTRIBUTE_BUFFER, ATTRIBUTE_BUFFER_CONTINUATION_3D}, see
 * prepare_attr_buf_descs(). Linear or 16x16 u-interleaved
 * (pan_access_tiled_image_unaligned()). */
static void
build_bindless_img_texel(nir_builder *b, nir_deref_instr *deref,
                         enum glsl_sampler_dim dim, bool is_array,
                         nir_def *coords, const struct lower_desc_ctx *ctx,
                         struct bindless_texel *t)
{
   nir_def *buf = load_bindless_desc(b, deref, 0, ctx);
   nir_def *cont = load_bindless_desc(b, deref, 16, ctx);
   nir_def *base = bindless_desc_pointer(b, buf);
   nir_def *w2 = nir_channel(b, buf, 2);
   nir_def *blk = nir_iand_imm(b, w2, BITFIELD_MASK(7));
   nir_def *interleaved =
      nir_ieq_imm(b, nir_iand_imm(b, nir_channel(b, buf, 0), BITFIELD_MASK(6)),
                  MALI_ATTRIBUTE_TYPE_3D_INTERLEAVED);
   nir_def *width = nir_iadd_imm(b, nir_ushr_imm(b, nir_channel(b, cont, 0), 16), 1);
   nir_def *height = nir_iadd_imm(
      b, nir_iand_imm(b, nir_channel(b, cont, 1), BITFIELD_MASK(16)), 1);
   nir_def *depth = nir_iadd_imm(b, nir_ushr_imm(b, nir_channel(b, cont, 1), 16), 1);
   nir_def *row = nir_channel(b, cont, 2);
   nir_def *slice = nir_channel(b, cont, 3);

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *x = nir_channel(b, coords, 0);
   nir_def *y = zero, *z = zero;
   switch (dim) {
   case GLSL_SAMPLER_DIM_1D:
      if (is_array)
         z = nir_channel(b, coords, 1);
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
      y = nir_channel(b, coords, 1);
      if (is_array)
         z = nir_channel(b, coords, 2);
      break;
   default:
      /* 3D, cube (z = layer * 6 + face) and multisampled (lowered to 3D by
       * pan_nir_lower_image_ms()). */
      y = nir_channel(b, coords, 1);
      z = nir_channel(b, coords, 2);
      break;
   }

   t->fmt = nir_ushr_imm(b, w2, 10);
   t->in_bounds = nir_iand(b, nir_ult(b, x, width),
                           nir_iand(b, nir_ult(b, y, height),
                                    nir_ult(b, z, depth)));

   nir_def *lin = nir_iadd(b, nir_imul(b, x, blk), nir_imul(b, y, row));
   nir_def *in_tile =
      nir_ixor(b, nir_imul_imm(b, spread4(b, y), 3), spread4(b, x));
   nir_def *tiled = nir_iadd(
      b, nir_imul(b, nir_ushr_imm(b, y, 4), row),
      nir_imul(b, nir_iadd(b, nir_ishl_imm(b, nir_ushr_imm(b, x, 4), 8), in_tile),
               blk));
   nir_def *off = nir_iadd(b, nir_bcsel(b, interleaved, tiled, lin),
                           nir_imul(b, z, slice));
   t->addr = nir_iadd(b, base, nir_u2u64(b, off));
}

static uint32_t
bindless_reg_fmt(nir_alu_type type)
{
   switch (type) {
   case nir_type_float16:
      return MALI_REGISTER_FILE_FORMAT_F16;
   case nir_type_int32:
      return MALI_REGISTER_FILE_FORMAT_I32;
   case nir_type_uint32:
      return MALI_REGISTER_FILE_FORMAT_U32;
   case nir_type_int16:
      return MALI_REGISTER_FILE_FORMAT_I16;
   case nir_type_uint16:
      return MALI_REGISTER_FILE_FORMAT_U16;
   default:
      return MALI_REGISTER_FILE_FORMAT_F32;
   }
}

/* MALI_INTERNAL_CONVERSION: LD_CVT/ST_CVT take the register format from it.
 */
static nir_def *
bindless_icd(nir_builder *b, nir_def *fmt, nir_alu_type type)
{
   return nir_ior_imm(b, fmt, bindless_reg_fmt(type) << 24);
}

/* Out of bounds loads read the zeroed page through the view format, which
 * gives the robustImageAccess2 (0, 0, 0, 0 or 1) without knowing the
 * format; null descriptors are out of bounds or zero-swizzled.
 */
static nir_def *
bindless_load(nir_builder *b, struct bindless_texel *t, unsigned num_comps,
              unsigned bit_size, nir_alu_type dest_type)
{
   nir_def *addr = nir_bcsel(b, t->in_bounds, t->addr,
                             load_desc_sysval(b, 64, desc.zero_addr));

   if (bit_size == 64) {
      nir_def *v = nir_load_global(b, 1, 64, addr, .align_mul = 8);
      nir_def *comps[4] = {v, nir_imm_int64(b, 0), nir_imm_int64(b, 0),
                           nir_imm_int64(b, 1)};
      return nir_vec(b, comps, num_comps);
   }

   return nir_load_global_cvt_pan(b, num_comps, bit_size, addr,
                                  bindless_icd(b, t->fmt, dest_type),
                                  .dest_type = dest_type);
}

static bool
lower_bindless_img_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                             const struct lower_desc_ctx *ctx)
{
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   const bool is_array = nir_intrinsic_image_array(intr);
   nir_def *coords = intr->src[1].ssa;
   struct bindless_texel t;

   if (dim == GLSL_SAMPLER_DIM_BUF)
      build_bindless_buf_texel(b, deref, nir_channel(b, coords, 0), ctx, &t);
   else
      build_bindless_img_texel(b, deref, dim, is_array, coords, ctx, &t);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_deref_load: {
      nir_def *res = bindless_load(b, &t, intr->def.num_components,
                                   intr->def.bit_size,
                                   nir_intrinsic_dest_type(intr));
      nir_def_replace(&intr->def, res);
      return true;
   }

   case nir_intrinsic_image_deref_store: {
      nir_def *data = intr->src[3].ssa;
      /* nir_shader_gather_info() does not count store_global_cvt_pan. */
      b->shader->info.writes_memory = true;
      nir_push_if(b, t.in_bounds);
      if (data->bit_size == 64) {
         nir_store_global(b, nir_channel(b, data, 0), t.addr, .align_mul = 8);
      } else {
         nir_alu_type src_type = nir_intrinsic_src_type(intr);
         nir_store_global_cvt_pan(
            b, data, t.addr, bindless_icd(b, t.fmt, src_type),
            .src_type = data->bit_size == 32 ? 32 : src_type);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }

   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      const unsigned bit_size = intr->def.bit_size;
      nir_atomic_op op = nir_intrinsic_atomic_op(intr);
      /* jm-v7 081: before the if, so the phi leads the merge block. */
      nir_def *zero = nir_imm_intN_t(b, 0, bit_size);
      nir_push_if(b, t.in_bounds);
      nir_def *res;
      if (intr->intrinsic == nir_intrinsic_image_deref_atomic_swap)
         res = nir_global_atomic_swap(b, bit_size, t.addr, intr->src[3].ssa,
                                      intr->src[4].ssa, .atomic_op = op);
      else
         res = nir_global_atomic(b, bit_size, t.addr, intr->src[3].ssa,
                                 .atomic_op = op);
      nir_pop_if(b, NULL);
      res = nir_if_phi(b, res, zero);
      nir_def_replace(&intr->def, res);
      return true;
   }

   default:
      UNREACHABLE("Unsupported bindless image op");
   }
}

/* texelFetch on a bindless uniform texel buffer. */
static void
lower_bindless_txf_buf(nir_builder *b, nir_tex_instr *tex,
                       nir_deref_instr *deref,
                       const struct lower_desc_ctx *ctx)
{
   int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   assert(coord_idx >= 0 && tex->op == nir_texop_txf);
   nir_def *x = nir_channel(b, tex->src[coord_idx].src.ssa, 0);
   struct bindless_texel t;

   build_bindless_buf_texel(b, deref, x, ctx, &t);
   nir_def *res = bindless_load(b, &t, tex->def.num_components,
                                tex->def.bit_size, tex->dest_type);
   nir_def_replace(&tex->def, res);
}
#endif /* PAN_ARCH < 9 */

static uint32_t
get_desc_array_stride(const struct panvk_descriptor_set_binding_layout *layout,
                      VkDescriptorType subtype)
{
   if (PAN_ARCH >= 9)
      return panvk_get_desc_stride(layout);

   if (layout->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
      return 1;

   /* On Bifrost, descriptors are copied from the sets to the final
    * descriptor tables which are per-type. For combined image-sampler,
    * the stride is {textures/samplers}_per_desc in this context;
    * otherwise the stride is one. */
   switch(subtype) {
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      return layout->textures_per_desc;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return layout->samplers_per_desc;
   default:
      UNREACHABLE("Invalid subtype");
   }
}

static void
lower_tex_ycbcr(nir_builder *b, nir_tex_instr *tex,
                const struct vk_ycbcr_conversion_state *conversion)
{
   b->cursor = nir_after_instr(&tex->instr);

   nir_def *raw = &tex->def;

   VkFormat y_format = vk_format_get_plane_format(conversion->format, 0);
   uint8_t bits = vk_format_get_bpc(y_format);
   uint32_t bpcs[3] = {bits, bits, bits};

#if PAN_ARCH < 14
   if (bits == 10) {
      /* Upon normalization, the 10-bit component is divided by 1020 (0xFF<<2)
       * instead of 1023. So here we have to scale down accordingly.
       */
      const float factor = 1020.0f / 1023.0f;
      nir_def *scale = nir_imm_vec4(b, factor, factor, factor, 1.0f);
      raw = nir_fmul(b, raw, scale);
   }
#endif

   nir_def *result = raw;
   if (conversion->ycbcr_model !=
       VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY) {
      result = nir_convert_ycbcr_to_rgb(b, conversion->ycbcr_model,
                                        conversion->ycbcr_range, raw, bpcs);
   }

   nir_def_rewrite_uses_after(&tex->def, result);

   b->cursor = nir_before_instr(&tex->instr);
}

static void
lower_tex_immutable(nir_builder *b, nir_tex_instr *tex,
                    const struct lower_desc_ctx *ctx)
{
   /* clang-format off */
   if (tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples ||
       tex->op == nir_texop_lod)
      return;
   /* clang-format on */

   int sampler_src_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (sampler_src_idx < 0)
      return;

   nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
   uint32_t set, binding, index_imm, max_idx;
   nir_def *index_ssa;
   get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                              &max_idx);

   const struct panvk_descriptor_set_layout *set_layout = ctx->set_layouts[set];
   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];

   if (!bind_layout->immutable_samplers)
      return;

   const struct panvk_sampler *sampler =
      bind_layout->immutable_samplers[index_imm];
   if (sampler && sampler->vk.ycbcr_conversion) {
      const struct vk_ycbcr_conversion_state *conversion =
         &sampler->vk.ycbcr_conversion->state;
      if (panvk_image_use_yuv_tex(PAN_ARCH, conversion->format))
         lower_tex_ycbcr(b, tex, conversion);
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, const struct lower_desc_ctx *ctx)
{
   bool progress = false;

   b->cursor = nir_before_instr(&tex->instr);

   /* Remove index for input attachments, since after this pass the index is
    * reinterpreted to mean the HW handle.
    */
   if (tex->input_attachment_index) {
      tex->texture_index = 0;
      int offset_src =
         nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
      if (offset_src >= 0)
         nir_tex_instr_remove_src(tex, offset_src);
   }

   lower_tex_immutable(b, tex, ctx);

#if PAN_ARCH < 9
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples) {
      int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      assert(tex_src_idx >= 0);
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);

      const enum glsl_sampler_dim dim = tex->sampler_dim;

      nir_def *res;
      switch (tex->op) {
      case nir_texop_txs:
         res = nir_channels(b, load_tex_size(b, deref, dim, tex->is_array, ctx),
                            nir_component_mask(tex->def.num_components));
         break;
      case nir_texop_query_levels:
         assert(tex->def.num_components == 1);
         res = load_tex_levels(b, deref, dim, ctx);
         break;
      case nir_texop_texture_samples:
         assert(tex->def.num_components == 1);
         res = load_tex_samples(b, deref, dim, ctx);
         break;
      default:
         UNREACHABLE("Unsupported texture query op");
      }

      nir_def_replace(&tex->def, res);
      return true;
   }

   /* The hardware clamps the first component of a LOD query to the range of
    * the sampler only, not to the levels of the view.
    */
   if (tex->op == nir_texop_lod) {
      int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      assert(tex_src_idx >= 0);
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_def *levels = load_tex_levels(b, deref, tex->sampler_dim, ctx);
      nir_def *max_lod = nir_u2f32(b, nir_iadd_imm(b, levels, -1));

      b->cursor = nir_after_instr(&tex->instr);
      nir_def *lod = nir_fmin(b, nir_channel(b, &tex->def, 0), max_lod);
      nir_def *res = nir_vec2(b, lod, nir_channel(b, &tex->def, 1));
      nir_def_rewrite_uses_after(&tex->def, res);
      b->cursor = nir_before_instr(&tex->instr);
      progress = true;
   }
#endif

#if PAN_ARCH < 9
   {
      int idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
      if (idx >= 0 && tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
         nir_deref_instr *deref = nir_src_as_deref(tex->src[idx].src);
         if (is_bindless_deref(deref, ctx)) {
            lower_bindless_txf_buf(b, tex, deref, ctx);
            return true;
         }
      }
   }
#endif

   uint32_t plane = 0;
   int sampler_src_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
#if PAN_ARCH < 9
   if (sampler_src_idx >= 0 && (ctx->direct_mask & PANVK_DIRECT_SAMPLER)) {
      nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
      plane = plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;

      sampler_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
      nir_tex_instr_remove_src(tex, sampler_src_idx);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);
      struct panvk_subdesc_info subdesc = get_sampler_subdesc_info(
         get_binding_layout(set, binding, ctx)->type, plane);

      tex->sampler_index = 0;
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset,
                            build_direct_index(b, deref, subdesc, ctx));
      progress = true;
   } else if (sampler_src_idx < 0 &&
              (ctx->direct_mask & PANVK_DIRECT_SAMPLER)) {
      /* Samplerless ops still need a valid sampler. */
      tex->sampler_index = 0;
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset,
                            load_desc_sysval(b, 32, desc.dummy_sampler_idx));
      progress = true;
   } else
#endif
   if (sampler_src_idx >= 0) {
      nir_def *plane_ssa = nir_steal_tex_src(tex, nir_tex_src_plane);
      plane =
         plane_ssa ? nir_src_as_uint(nir_src_for_ssa(plane_ssa)) : 0;

      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
      nir_tex_instr_remove_src(tex, sampler_src_idx);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa, &max_idx);

      const struct panvk_descriptor_set_layout *set_layout =
         get_set_layout(set, ctx);
      const struct panvk_descriptor_set_binding_layout *bind_layout =
         &set_layout->bindings[binding];
      struct panvk_subdesc_info subdesc =
         get_sampler_subdesc_info(bind_layout->type, plane);
      uint32_t desc_stride = get_desc_array_stride(bind_layout, subdesc.type);
      uint32_t sampler_index =
         shader_desc_idx(set, binding, subdesc, index_imm, ctx) +
         index_imm * desc_stride;

#if PAN_ARCH >= 9
      nir_def *handle = nir_imm_int(b, sampler_index);
      if (index_ssa != NULL)
         handle = nir_iadd(b, handle, nir_imul_imm(b, index_ssa, desc_stride));
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, handle);
#else
      tex->sampler_index = sampler_index;
      if (index_ssa != NULL) {
         nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset,
                               nir_imul_imm(b, index_ssa, desc_stride));
      }
#endif
      progress = true;
   } else {
#if PAN_ARCH >= 9
      const uint32_t handle = ctx->desc_info.dummy_sampler_handle;
      nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle,
                            nir_imm_int(b, handle));
      progress = true;
#endif
   }

   int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
#if PAN_ARCH < 9
   if (tex_src_idx >= 0 && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       (ctx->direct_mask & PANVK_DIRECT_TEX)) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_tex_instr_remove_src(tex, tex_src_idx);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);
      struct panvk_subdesc_info subdesc = get_tex_subdesc_info(
         get_binding_layout(set, binding, ctx)->type, plane);

      tex->texture_index = 0;
      nir_tex_instr_add_src(tex, nir_tex_src_texture_offset,
                            build_direct_index(b, deref, subdesc, ctx));
      return true;
   }
#endif
   if (tex_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_tex_instr_remove_src(tex, tex_src_idx);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);

      const struct panvk_descriptor_set_layout *set_layout =
         get_set_layout(set, ctx);
      const struct panvk_descriptor_set_binding_layout *bind_layout =
         &set_layout->bindings[binding];
      struct panvk_subdesc_info subdesc =
         get_tex_subdesc_info(bind_layout->type, plane);
      uint32_t desc_stride = get_desc_array_stride(bind_layout, subdesc.type);
      uint32_t texture_index =
         shader_desc_idx(set, binding, subdesc, index_imm, ctx) +
         index_imm * desc_stride;

#if PAN_ARCH >= 9
      nir_def *handle = nir_imm_int(b, texture_index);
      if (index_ssa != NULL)
         handle = nir_iadd(b, handle, nir_imul_imm(b, index_ssa, desc_stride));
      nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
#else
      tex->texture_index = texture_index;
      if (index_ssa != NULL) {
         nir_tex_instr_add_src(tex, nir_tex_src_texture_offset,
                               nir_imul_imm(b, index_ssa, desc_stride));
      }
#endif
      progress = true;
   } else {
      UNREACHABLE("nir_op_tex must have a texture deref");
   }

   return progress;
}

static nir_def *
get_img_index(nir_builder *b, nir_deref_instr *deref,
              const struct lower_desc_ctx *ctx)
{
   uint32_t set, binding, index_imm, max_idx;
   nir_def *index_ssa;
   get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                              &max_idx);

   ASSERTED const struct panvk_descriptor_set_binding_layout *bind_layout =
      get_binding_layout(set, binding, ctx);
   assert(bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          bind_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
          bind_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
          bind_layout->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT);

   unsigned img_offset =
      shader_desc_idx(set, binding, NO_SUBDESC, index_imm, ctx);

   if (index_ssa == NULL) {
      return nir_imm_int(b, img_offset + index_imm);
   } else {
      assert(index_imm == 0);
      return nir_iadd_imm(b, index_ssa, img_offset);
   }
}

static bool
lower_img_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                    struct lower_desc_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);

#if PAN_ARCH < 9
   /* jm-v7 101: the 22-bit hardware format of a storage image or texel
    * buffer, read from the set. Images pack it above the texel stride in
    * word 2 (panvk_vX_image_view.c), texel buffers have it in their
    * ATTRIBUTE word (word 4, bits 10..31).
    */
   if (intr->intrinsic == nir_intrinsic_image_deref_format) {
      const bool buf = nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF;
      nir_def *w = load_resource_deref_desc(
         b, deref,
         buf ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
             : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         buf ? 16 : 8, 1, 32, ctx);
      nir_def_replace(&intr->def, nir_ushr_imm(b, w, 10));
      return true;
   }

   if (intr->intrinsic == nir_intrinsic_image_deref_size ||
       intr->intrinsic == nir_intrinsic_image_deref_samples) {
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
      bool is_array = nir_intrinsic_image_array(intr);

      nir_def *res;
      switch (intr->intrinsic) {
      case nir_intrinsic_image_deref_size:
         res = nir_channels(b, load_img_size(b, deref, dim, is_array, ctx),
                            nir_component_mask(intr->def.num_components));
         break;
      case nir_intrinsic_image_deref_samples:
         res = load_img_samples(b, deref, dim, ctx);
         break;
      default:
         UNREACHABLE("Unsupported image query op");
      }

      nir_def_replace(&intr->def, res);
      return true;
   }

   if (is_bindless_deref(deref, ctx))
      return lower_bindless_img_intrinsic(b, intr, ctx);
#endif

   nir_rewrite_image_intrinsic(intr, get_img_index(b, deref, ctx),
                               nir_image_intrinsic_type_default);

   return true;
}

/* Residency codes are 1 for resident and 0 otherwise. */

/* Whether an address is in an unbound tile: load from the RESIDENT view of the
 * arena, which is zero where a resource is bound. An address outside of the
 * arena loads itself, as the access next to it does. That is cheaper than a
 * branch. */
nir_def *
panvk_per_arch(nir_sparse_unbound)(nir_builder *b, nir_def *addr)
{
   nir_def *arena = load_sysval(b, common, 32, sparse_arena);
   nir_def *slice_hi = nir_channel(b, arena, 1);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, addr);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, addr);
   nir_def *in_read_slice =
      nir_ult(b, nir_isub(b, hi, nir_channel(b, arena, 0)), slice_hi);
   nir_def *probe_hi =
      nir_bcsel(b, in_read_slice,
                nir_iadd(b, hi, nir_ishl_imm(b, slice_hi, 1)), hi);
   nir_def *word = nir_load_global(
      b, 1, 32, nir_pack_64_2x32_split(b, nir_iand_imm(b, lo, ~3u), probe_hi),
      .align_mul = 4);

   return nir_iand(b, in_read_slice, nir_ine_imm(b, word, 0));
}

static nir_def *
build_address_residency(nir_builder *b, nir_def *addr)
{
   return nir_b2i32(b,
                    nir_inot(b, panvk_per_arch(nir_sparse_unbound)(b, addr)));
}

/* The deref sources of tex are still there. */
static nir_def *
build_tex_residency(nir_builder *b, nir_tex_instr *tex,
                    const struct lower_desc_ctx *ctx)
{
   nir_deref_instr *deref = nir_src_as_deref(
      tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_deref)].src);

#if PAN_ARCH >= 9
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      nir_def *index =
         tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
      nir_def *addr = nir_lea_buf_pan(b, get_img_index(b, deref, ctx),
                                      nir_channel(b, index, 0));
      return build_address_residency(b, nir_pack_64_2x32(b, addr));
   }
#endif

#if PAN_ARCH >= 9
   nir_def *probe_idx = nir_ushr_imm(
      b,
      load_resource_deref_desc(b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 28, 1,
                               32, ctx),
      16);
#else
   /* The descriptor has no free bits: the probe descriptor is right in front
    * of the payload it points to, see prepare_sparse_probe(). */
   nir_def *payload = load_resource_deref_desc(
      b, deref, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16, 2, 32, ctx);
   nir_def *probe_idx =
      nir_ior(b, nir_ushr_imm(b, nir_channel(b, payload, 0), 5),
              nir_ishl_imm(b, nir_channel(b, payload, 1), 27));
   static_assert(PANVK_DESCRIPTOR_SIZE == 32, "shifts above");
#endif

   /* The same access on the probe descriptor. The red channel is zero if every
    * texel with a weight is resident. */
   nir_tex_instr *probe =
      nir_instr_as_tex(nir_instr_clone(b->shader, &tex->instr));
   probe->is_sparse = false;
   probe->is_shadow = false;
   probe->is_new_style_shadow = false;
   probe->dest_type = nir_type_float32;
   probe->component = 0;
   probe->def.num_components = 4;
   probe->def.bit_size = 32;
   nir_builder_instr_insert(b, &probe->instr);
   int comparator = nir_tex_instr_src_index(probe, nir_tex_src_comparator);
   if (comparator >= 0)
      nir_tex_instr_remove_src(probe, comparator);

   lower_tex(b, probe, ctx);
   b->cursor = nir_before_instr(&probe->instr);
#if PAN_ARCH >= 9
   nir_src_rewrite(
      &probe->src[nir_tex_instr_src_index(probe, nir_tex_src_texture_handle)].src,
      pan_nir_res_handle(b, PANVK_SPARSE_RES_TABLE, 0, probe_idx));
#else
   /* scan_direct_tex_access() gave the shader the direct table. */
   nir_src_rewrite(
      &probe->src[nir_tex_instr_src_index(probe, nir_tex_src_texture_offset)].src,
      nir_iadd(b, load_sysval(b, common, 32, sparse_probe_bias), probe_idx));
#endif

   b->cursor = nir_after_instr(&probe->instr);
   nir_def *absent = nir_fneu_imm(b, nir_channel(b, &probe->def, 0), 0.0);
   for (uint32_t i = 1; tex->op == nir_texop_tg4 && i < 4; i++) {
      absent = nir_ior(
         b, absent, nir_fneu_imm(b, nir_channel(b, &probe->def, i), 0.0));
   }
   return nir_b2i32(b, nir_inot(b, absent));
}

/* Replace a vector whose last channel is the residency code by one without. */
static void
split_residency_code(nir_builder *b, nir_def *def, nir_def *code)
{
   const uint32_t data_comps = def->num_components - 1;
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   b->cursor = nir_after_def(def);
   def->num_components = data_comps;
   for (uint32_t i = 0; i < data_comps; i++)
      comps[i] = nir_channel(b, def, i);
   comps[data_comps] = nir_u2uN(b, code, def->bit_size);
   nir_def_rewrite_uses_after(def, nir_vec(b, comps, data_comps + 1));
}

#if PAN_ARCH < 9
/* Loads that are not a texture access use the address computations of bindless
 * descriptors: the address is needed anyway, and they check the bounds. */
static void
lower_sparse_texel_load(nir_builder *b, nir_def *def, nir_alu_type dest_type,
                        struct bindless_texel *t)
{
   const uint32_t data_comps = def->num_components - 1;
   nir_def *data = bindless_load(b, t, data_comps, def->bit_size, dest_type);
   nir_def *code = build_address_residency(
      b, nir_bcsel(b, t->in_bounds, t->addr,
                   load_desc_sysval(b, 64, desc.zero_addr)));
   nir_def *comps[NIR_MAX_VEC_COMPONENTS];

   for (uint32_t i = 0; i < data_comps; i++)
      comps[i] = nir_channel(b, data, i);
   comps[data_comps] = nir_u2uN(b, code, def->bit_size);
   nir_def_replace(def, nir_vec(b, comps, data_comps + 1));
}
#endif

static bool
lower_sparse_tex(nir_builder *b, nir_tex_instr *tex,
                 const struct lower_desc_ctx *ctx)
{
   b->cursor = nir_before_instr(&tex->instr);

#if PAN_ARCH < 9
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      nir_deref_instr *deref = nir_src_as_deref(
         tex->src[nir_tex_instr_src_index(tex, nir_tex_src_texture_deref)].src);
      nir_def *index =
         tex->src[nir_tex_instr_src_index(tex, nir_tex_src_coord)].src.ssa;
      struct bindless_texel t;

      build_bindless_buf_texel(b, deref, nir_channel(b, index, 0), ctx, &t);
      lower_sparse_texel_load(b, &tex->def, tex->dest_type, &t);
      return true;
   }
#endif

   nir_def *code = build_tex_residency(b, tex, ctx);

   tex->is_sparse = false;
   split_residency_code(b, &tex->def, code);
   return lower_tex(b, tex, ctx);
}

static bool
lower_sparse_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                       struct lower_desc_ctx *ctx)
{
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_is_sparse_texels_resident:
      nir_def_replace(&intr->def, nir_ine_imm(b, intr->src[0].ssa, 0));
      return true;

   case nir_intrinsic_sparse_residency_code_and:
      nir_def_replace(&intr->def,
                      nir_iand(b, intr->src[0].ssa, intr->src[1].ssa));
      return true;

   case nir_intrinsic_image_deref_sparse_load: {
#if PAN_ARCH < 9
      const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      nir_def *coords = intr->src[1].ssa;
      struct bindless_texel t;

      if (dim == GLSL_SAMPLER_DIM_BUF)
         build_bindless_buf_texel(b, deref, nir_channel(b, coords, 0), ctx, &t);
      else
         build_bindless_img_texel(b, deref, dim, nir_intrinsic_image_array(intr),
                                  coords, ctx, &t);
      lower_sparse_texel_load(b, &intr->def, nir_intrinsic_dest_type(intr), &t);
      return true;
#else
      nir_def *addr = nir_image_texel_address(
         b, 64,
         get_img_index(b, nir_src_as_deref(intr->src[0]), ctx),
         intr->src[1].ssa, intr->src[2].ssa,
         .image_dim = nir_intrinsic_image_dim(intr),
         .image_array = nir_intrinsic_image_array(intr),
         .format = nir_intrinsic_format(intr));
      nir_def *code = build_address_residency(b, addr);

      intr->intrinsic = nir_intrinsic_image_deref_load;
      intr->num_components--;
      split_residency_code(b, &intr->def, code);
      return lower_img_intrinsic(b, intr, ctx);
#endif
   }

   default:
      UNREACHABLE("not a sparse intrinsic");
   }
}

static bool
lower_load_constant(nir_builder *b, nir_intrinsic_instr *intr,
                    UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_constant)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   /* On Valhall the backend resolves load_constant_base_ptr to the inline
    * pool's PC. Bifrost has no such pool, so point at the separate data
    * buffer whose address is passed through a sysval.
    */
   nir_def *offset =
      nir_iadd_imm(b, intr->src[0].ssa, nir_intrinsic_base(intr));
   nir_def *base = PAN_ARCH >= 9
                      ? nir_load_constant_base_ptr(b, 1, 64)
                      : load_sysval(b, common, 64, constant_data);
   nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
   nir_def *val = nir_load_global_constant(
      b, intr->def.num_components, intr->def.bit_size, addr,
      .access = ACCESS_CAN_REORDER | ACCESS_NON_WRITEABLE,
      .align_mul = nir_intrinsic_align_mul(intr),
      .align_offset = nir_intrinsic_align_offset(intr));

   nir_def_replace(&intr->def, val);

   return true;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr,
                struct lower_desc_ctx *ctx)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index:
   case nir_intrinsic_vulkan_resource_reindex:
   case nir_intrinsic_load_vulkan_descriptor:
      return lower_res_intrinsic(b, intr, ctx);
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
#if PAN_ARCH < 9
   case nir_intrinsic_image_deref_format:
#endif
      return lower_img_intrinsic(b, intr, ctx);
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_is_sparse_texels_resident:
   case nir_intrinsic_sparse_residency_code_and:
      return lower_sparse_intrinsic(b, intr, ctx);
   default:
      return false;
   }
}

static bool
lower_descriptors_instr(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_desc_ctx *ctx = data;

   switch (instr->type) {
   case nir_instr_type_tex:
      if (nir_instr_as_tex(instr)->is_sparse)
         return lower_sparse_tex(b, nir_instr_as_tex(instr), ctx);
      return lower_tex(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static void
record_binding(struct lower_desc_ctx *ctx, unsigned set, unsigned binding,
               struct panvk_subdesc_info subdesc, uint32_t max_idx)
{
   const struct panvk_descriptor_set_layout *set_layout = ctx->set_layouts[set];
   const struct panvk_descriptor_set_binding_layout *binding_layout =
      &set_layout->bindings[binding];
   ASSERTED uint32_t desc_stride = panvk_get_desc_stride(binding_layout);
   ASSERTED uint32_t max_desc_stride = MAX2(
      binding_layout->samplers_per_desc + binding_layout->textures_per_desc, 1);

   assert(desc_stride >= 1 && desc_stride <= max_desc_stride);
   ctx->desc_info.used_set_mask |= BITFIELD_BIT(set);

   /* On valhall, we only record dynamic bindings, others are accessed directly
    * from the set. */
   if (PAN_ARCH >= 9 && !vk_descriptor_type_is_dynamic(binding_layout->type))
      return;

   /* SSBOs are accessed directly from the sets, no need to record accesses
    * to such resources. Same for bindless bindings (jm-v7 050). */
   if (PAN_ARCH < 9 &&
       (binding_layout->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
        panvk_binding_is_bindless(binding_layout)))
      return;

   struct desc_id src = {
      .set = set,
      .sampler_subdesc = subdesc.type == VK_DESCRIPTOR_TYPE_SAMPLER,
      .binding = binding,
   };
   uint32_t *entry = _mesa_hash_table_u64_search(ctx->ht, src.ht_key);
   uint32_t old_desc_count = (uintptr_t)entry;
   /* with an IUB, we only need to copy the buffer descriptor. */
   const uint32_t binding_desc_count =
      binding_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
         ? 1
         : binding_layout->desc_count;
   uint32_t new_desc_count =
      max_idx == UINT32_MAX ? binding_desc_count : max_idx + 1;

   assert(new_desc_count <= binding_layout->desc_count);

   if (old_desc_count >= new_desc_count)
      return;

   _mesa_hash_table_u64_insert(ctx->ht, src.ht_key,
                               (void *)(uintptr_t)new_desc_count);

   uint32_t desc_count_diff = new_desc_count - old_desc_count;

#if PAN_ARCH < 9
   if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
      ctx->desc_info.dyn_ubos.count += desc_count_diff;
   } else if (binding_layout->type ==
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
      ctx->desc_info.dyn_ssbos.count += desc_count_diff;
   } else {
      uint32_t table =
         desc_type_to_table_type(binding_layout, src.sampler_subdesc);

      assert(table < PANVK_BIFROST_DESC_TABLE_COUNT);
      ctx->desc_info.others[table].count +=
         desc_count_diff * get_desc_array_stride(binding_layout, subdesc.type);
   }
#else
   ctx->desc_info.dyn_bufs.count += desc_count_diff;
#endif
}

static uint32_t *
fill_copy_descs_for_binding(struct lower_desc_ctx *ctx, unsigned set,
                            unsigned binding, bool sampler_subdesc,
                            uint32_t desc_count)
{
   assert(desc_count);

   const struct panvk_descriptor_set_layout *set_layout = ctx->set_layouts[set];
   const struct panvk_descriptor_set_binding_layout *binding_layout =
      &set_layout->bindings[binding];
   uint32_t desc_stride = panvk_get_desc_stride(binding_layout);
   uint32_t *first_entry = NULL;
   struct panvk_subdesc_info subdesc_info =
      sampler_subdesc ? get_sampler_subdesc_info(binding_layout->type, 0)
                      : NO_SUBDESC;

   assert(desc_count <= binding_layout->desc_count);

   for (uint32_t i = 0; i < desc_count; i++) {
      const uint32_t subdesc_offset =
         get_subdesc_idx(binding_layout, i, subdesc_info);
      uint32_t src_idx =
         binding_layout->desc_idx + (i * desc_stride) + subdesc_offset;
      struct lower_desc_map *map;

#if PAN_ARCH < 9
      if (binding_layout->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
         map = &ctx->desc_info.dyn_ubos;
      } else if (binding_layout->type ==
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
         map = &ctx->desc_info.dyn_ssbos;
      } else {
         uint32_t dst_table =
            desc_type_to_table_type(binding_layout, sampler_subdesc);

         assert(dst_table < PANVK_BIFROST_DESC_TABLE_COUNT);
         map = &ctx->desc_info.others[dst_table];
      }
#else
      map = &ctx->desc_info.dyn_bufs;
#endif

      if (!first_entry)
         first_entry = &map->map[map->count];

      uint32_t desc_array_stride = get_desc_array_stride(
         binding_layout, sampler_subdesc ? VK_DESCRIPTOR_TYPE_SAMPLER
                                         : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);

      for (uint32_t j = 0; j < desc_array_stride; j++)
         map->map[map->count++] = COPY_DESC_HANDLE(set, src_idx + j);
   }

   return first_entry;
}

static void
create_copy_table(nir_shader *nir, struct lower_desc_ctx *ctx)
{
   struct lower_desc_info *desc_info = &ctx->desc_info;
   uint32_t copy_count;

#if PAN_ARCH < 9
   copy_count = desc_info->dyn_ubos.count + desc_info->dyn_ssbos.count;
   for (uint32_t i = 0; i < PANVK_BIFROST_DESC_TABLE_COUNT; i++)
      copy_count += desc_info->others[i].count;
#else
   uint32_t dummy_sampler_idx;
   switch (nir->info.stage) {
   case MESA_SHADER_VERTEX:
      /* Dummy sampler comes after the vertex attributes. */
      dummy_sampler_idx = MAX_VS_ATTRIBS;
      break;
   case MESA_SHADER_TESS_CTRL:
   case MESA_SHADER_TESS_EVAL:
   case MESA_SHADER_GEOMETRY:
      /* Dummy sampler comes first. */
      dummy_sampler_idx = 0;
      break;
   case MESA_SHADER_FRAGMENT:
      /* Dummy sampler comes after the varyings. */
      dummy_sampler_idx = desc_info->num_varying_attr_descs;
      break;
   case MESA_SHADER_COMPUTE:
      dummy_sampler_idx = 0;
      break;
   default:
      UNREACHABLE("unexpected stage");
   }
   desc_info->dummy_sampler_handle = pan_res_handle(0, dummy_sampler_idx);

   copy_count = desc_info->dyn_bufs.count;
#endif

   if (copy_count == 0)
      return;

#if PAN_ARCH < 9
   uint32_t *copy_table = rzalloc_array(ctx->ht, uint32_t, copy_count);

   assert(copy_table);
   desc_info->dyn_ubos.map = copy_table;
   copy_table += desc_info->dyn_ubos.count;
   desc_info->dyn_ubos.count = 0;
   desc_info->dyn_ssbos.map = copy_table;
   copy_table += desc_info->dyn_ssbos.count;
   desc_info->dyn_ssbos.count = 0;

   for (uint32_t i = 0; i < PANVK_BIFROST_DESC_TABLE_COUNT; i++) {
      desc_info->others[i].map = copy_table;
      copy_table += desc_info->others[i].count;
      desc_info->others[i].count = 0;
   }
#else
   /* Dynamic buffers come after the dummy sampler. */
   desc_info->dyn_bufs_start = dummy_sampler_idx + 1;

   desc_info->dyn_bufs.map = rzalloc_array(ctx->ht, uint32_t, copy_count);
   desc_info->dyn_bufs.count = 0;
   assert(desc_info->dyn_bufs.map);
#endif

   hash_table_u64_foreach(ctx->ht, he) {
      /* We use the upper binding bit to encode the subdesc index. */
      uint32_t desc_count = (uintptr_t)he.data;
      struct desc_id src = {
         .ht_key = he.key,
      };

      /* Until now, we were just using the hash table to track descriptors
       * count, but after that point, it's a <set,binding> -> <table_index>
       * map. */
      void *new_data = fill_copy_descs_for_binding(
         ctx, src.set, src.binding, src.sampler_subdesc, desc_count);
      _mesa_hash_table_u64_replace(ctx->ht, &he, new_data);
   }
}

/* TODO: Texture instructions support bindless through DTSEL_IMM(63),
 * which would save us copies of the texture/sampler descriptors. */
static bool
collect_tex_desc_access(nir_builder *b, nir_tex_instr *tex,
                        struct lower_desc_ctx *ctx)
{
   bool recorded = false;
   uint32_t plane = 0;
   int sampler_src_idx =
      nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (sampler_src_idx >= 0) {
      int plane_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_plane);
      if (plane_src_idx >= 0)
         plane = nir_src_as_uint(tex->src[plane_src_idx].src);

      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);
      const struct panvk_descriptor_set_layout *set_layout =
         ctx->set_layouts[set];
      const struct panvk_descriptor_set_binding_layout *binding_layout =
         &set_layout->bindings[binding];
      struct panvk_subdesc_info subdesc =
         get_sampler_subdesc_info(binding_layout->type, plane);

#if PAN_ARCH < 9
      if (ctx->direct_mask & PANVK_DIRECT_SAMPLER)
         ctx->desc_info.used_set_mask |= BITFIELD_BIT(set);
      else
#endif
         record_binding(ctx, set, binding, subdesc, max_idx);
      recorded = true;
   }

   int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (tex_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);

      uint32_t set, binding, index_imm, max_idx;
      nir_def *index_ssa;
      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);
      const struct panvk_descriptor_set_layout *set_layout =
         ctx->set_layouts[set];
      const struct panvk_descriptor_set_binding_layout *binding_layout =
         &set_layout->bindings[binding];
      struct panvk_subdesc_info subdesc =
         get_tex_subdesc_info(binding_layout->type, plane);

#if PAN_ARCH < 9
      if ((ctx->direct_mask & PANVK_DIRECT_TEX) &&
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         ctx->desc_info.used_set_mask |= BITFIELD_BIT(set);
      else
#endif
         record_binding(ctx, set, binding, subdesc, max_idx);
      recorded = true;
   }

   return recorded;
}

#if PAN_ARCH < 9
/* Texture/sampler accesses to bindless bindings switch the whole shader's
 * texture/sampler table to direct indexing (jm-v7 050). So does residency
 * feedback, for the probe table (panvk_sparse.h). */
static bool
scan_direct_tex_access(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_desc_ctx *ctx = data;

   if (instr->type != nir_instr_type_tex)
      return false;

   nir_tex_instr *tex = nir_instr_as_tex(instr);
   int idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   if (idx >= 0 && tex->sampler_dim != GLSL_SAMPLER_DIM_BUF &&
       (tex->is_sparse ||
        is_bindless_deref(nir_src_as_deref(tex->src[idx].src), ctx)))
      ctx->direct_mask |= PANVK_DIRECT_TEX;

   idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (idx >= 0 && is_bindless_deref(nir_src_as_deref(tex->src[idx].src), ctx))
      ctx->direct_mask |= PANVK_DIRECT_SAMPLER;

   return false;
}
#endif

static bool
collect_intr_desc_access(nir_builder *b, nir_intrinsic_instr *intrin,
                         struct lower_desc_ctx *ctx)
{
   switch (intrin->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set, binding;

      set = nir_intrinsic_desc_set(intrin);
      binding = nir_intrinsic_binding(intrin);

      /* TODO: walk the reindex chain from load_vulkan_descriptor() to try and
       * guess the max index. */
      record_binding(ctx, set, binding, NO_SUBDESC, UINT32_MAX);
      return true;
   }

   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples: {
      nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
      unsigned set, binding, index_imm, max_idx;
      nir_def *index_ssa;

      get_resource_deref_binding(deref, &set, &binding, &index_imm, &index_ssa,
                                 &max_idx);
      record_binding(ctx, set, binding, NO_SUBDESC, max_idx);
      return true;
   }
   default:
      return false;
   }
}

static bool
collect_instr_desc_access(nir_builder *b, nir_instr *instr, void *data)
{
   struct lower_desc_ctx *ctx = data;

   switch (instr->type) {
   case nir_instr_type_tex:
#if PAN_ARCH >= 9
      if (nir_instr_as_tex(instr)->is_sparse &&
          nir_instr_as_tex(instr)->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         ctx->desc_info.sparse_probes = true;
#endif
      return collect_tex_desc_access(b, nir_instr_as_tex(instr), ctx);
   case nir_instr_type_intrinsic:
      return collect_intr_desc_access(b, nir_instr_as_intrinsic(instr), ctx);
   default:
      return false;
   }
}

static void
upload_shader_desc_info(struct panvk_device *dev,
                        struct panvk_shader_desc_info *desc_info,
                        const struct lower_desc_info *lower_info)
{
#if PAN_ARCH < 9
   unsigned copy_count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(desc_info->others.count); i++) {
      desc_info->others.count[i] = lower_info->others[i].count;
      copy_count += lower_info->others[i].count;
   }

   if (copy_count > 0) {
      desc_info->others.map = panvk_pool_upload_aligned(
         &dev->mempools.rw, lower_info->others[0].map,
         copy_count * sizeof(uint32_t), sizeof(uint32_t));
   }

   assert(lower_info->dyn_ubos.count <=
          ARRAY_SIZE(desc_info->dyn_ubos.map));
   desc_info->dyn_ubos.count = lower_info->dyn_ubos.count;
   if (lower_info->dyn_ubos.count != 0)
      memcpy(desc_info->dyn_ubos.map, lower_info->dyn_ubos.map,
             lower_info->dyn_ubos.count * sizeof(*desc_info->dyn_ubos.map));
   assert(lower_info->dyn_ssbos.count <=
          ARRAY_SIZE(desc_info->dyn_ssbos.map));
   desc_info->dyn_ssbos.count = lower_info->dyn_ssbos.count;
   if (lower_info->dyn_ssbos.count != 0)
      memcpy(
         desc_info->dyn_ssbos.map, lower_info->dyn_ssbos.map,
         lower_info->dyn_ssbos.count * sizeof(*desc_info->dyn_ssbos.map));
#else
   assert(lower_info->dyn_bufs.count <=
          ARRAY_SIZE(desc_info->dyn_bufs.map));
   desc_info->dyn_bufs.count = lower_info->dyn_bufs.count;
   if (lower_info->dyn_bufs.count != 0)
      memcpy(desc_info->dyn_bufs.map, lower_info->dyn_bufs.map,
             lower_info->dyn_bufs.count * sizeof(*desc_info->dyn_bufs.map));
#endif

   desc_info->used_set_mask = lower_info->used_set_mask;
#if PAN_ARCH >= 9
   desc_info->sparse_probes = lower_info->sparse_probes;
#endif
}

#if PAN_ARCH >= 9
static bool
lower_iubs_to_ubo_loads(nir_builder *b, nir_intrinsic_instr *intrin, void *data)
{
   const struct lower_desc_ctx *ctx = data;

   if (intrin->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   /* attempt to resolve the index src, potentially through a reindex chain. */
   nir_intrinsic_instr *index = nir_src_as_intrinsic(intrin->src[0]);
   while (index != NULL &&
          index->intrinsic == nir_intrinsic_vulkan_resource_reindex)
      index = nir_src_as_intrinsic(index->src[0]);

   if (index == NULL || index->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;

   /* IUBs are UBOs in shaders, so we should always reach a set+binding */
   const uint32_t set = nir_intrinsic_desc_set(index);
   const uint32_t binding = nir_intrinsic_binding(index);
   const struct panvk_descriptor_set_binding_layout *layout =
      get_binding_layout(set, binding, ctx);
   if (layout->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return false;

   /* redirect the UBO set/binding to set + offset in table 62 */
   b->cursor = nir_before_instr(&intrin->instr);

   nir_def *iub_table_idx = nir_vec3(
      /* user sets start from index 1 */
      b, pan_nir_res_handle(b, VALHALL_RESOURCE_TABLE_IDX, set + 1, NULL),
      nir_imm_int(b, 0),
      nir_imm_int(b, layout->desc_idx * PANVK_DESCRIPTOR_SIZE));

   nir_def_replace(&intrin->def, iub_table_idx);
   return true;
}
#endif


#if PAN_ARCH < 10
static nir_def *
minmax_reduce2(nir_builder *b, nir_def *a, nir_def *c, nir_def *is_min)
{
   return nir_bcsel(b, is_min, nir_fmin(b, a, c), nir_fmax(b, a, c));
}

/* Texture op on the texture and sampler of tex. */
static nir_def *
minmax_tex(nir_builder *b, nir_tex_instr *tex, nir_texop op, nir_def *coord,
           nir_def *lod)
{
   const bool sampler = coord != NULL;
   nir_def *def = nir_build_tex(
      b, op, .coord = coord, .lod = lod,
      .texture_deref = nir_get_tex_deref(tex, nir_tex_src_texture_deref),
      .sampler_deref =
         sampler ? nir_get_tex_deref(tex, nir_tex_src_sampler_deref) : NULL);
   nir_tex_instr *new_tex = nir_instr_as_tex(nir_def_instr(def));
   new_tex->texture_non_uniform = tex->texture_non_uniform;
   new_tex->sampler_non_uniform = sampler && tex->sampler_non_uniform;
   return def;
}

/* Mip level the sampler selects for tex. samp_w12 is the LOD clamp (word 1)
 * and the LOD bias (word 2) of the SAMPLER descriptor.
 * shortcut: VK_SAMPLER_MIPMAP_MODE_LINEAR reduces over the nearest mip only,
 * reduce over both mips when an application needs it.
 */
static nir_def *
minmax_level(nir_builder *b, nir_tex_instr *tex, nir_def *coord,
             nir_def *samp_w12, nir_def *samp_bias)
{
   const unsigned comps = tex->coord_components - tex->is_array;
   nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
   nir_def *bias = nir_get_tex_src(tex, nir_tex_src_bias);
   nir_def *min_lod = nir_get_tex_src(tex, nir_tex_src_min_lod);
   nir_def *ddx = nir_get_tex_src(tex, nir_tex_src_ddx);
   nir_def *ddy = nir_get_tex_src(tex, nir_tex_src_ddy);

   if (lod) {
      lod = nir_fadd(b, nir_f2f32(b, lod), samp_bias);
   } else if (ddx) {
      /* Cube gradients are already lowered, see pan_preprocess_nir(). */
      nir_def *size = nir_i2f32(
         b, nir_trim_vector(b, minmax_tex(b, tex, nir_texop_txs, NULL, NULL),
                            comps));
      ddx = nir_fmul(b, nir_f2f32(b, ddx), size);
      ddy = nir_fmul(b, nir_f2f32(b, ddy), size);
      lod = nir_flog2(
         b, nir_fmax(b, nir_fdot(b, ddx, ddx), nir_fdot(b, ddy, ddy)));
      lod = nir_fadd(b, nir_fmul_imm(b, lod, 0.5), samp_bias);
   } else {
      /* The unclamped LOD, with the sampler bias. A query has no layer. */
      nir_def *uv = nir_trim_vector(b, coord, comps);
      lod = minmax_tex(b, tex, nir_texop_lod, coord, NULL);
      nir_tex_instr *query = nir_instr_as_tex(nir_def_instr(lod));
      query->coord_components = comps;
      nir_src_rewrite(
         &query->src[nir_tex_instr_src_index(query, nir_tex_src_coord)].src, uv);
      lod = nir_channel(b, lod, 1);
   }

   if (bias)
      lod = nir_fadd(b, lod, nir_f2f32(b, bias));
   if (min_lod)
      lod = nir_fmax(b, lod, nir_f2f32(b, min_lod));

   nir_def *w1 = nir_channel(b, samp_w12, 0);
   nir_def *samp_min = nir_fmul_imm(
      b, nir_u2f32(b, nir_ubitfield_extract_imm(b, w1, 0, 13)), 1.0 / 256);
   nir_def *samp_max = nir_fmul_imm(
      b, nir_u2f32(b, nir_ubitfield_extract_imm(b, w1, 16, 13)), 1.0 / 256);
   lod = nir_fmin(b, nir_fmax(b, lod, samp_min), samp_max);

   nir_def *level = nir_f2i32(
      b, nir_fadd_imm(b, nir_fceil(b, nir_fadd_imm(b, lod, 0.5)), -1.0));
   nir_def *levels = minmax_tex(b, tex, nir_texop_query_levels, NULL, NULL);
   return nir_imax_imm(b, nir_imin(b, level, nir_iadd_imm(b, levels, -1)), 0);
}

static nir_def *
emit_minmax_tg4(nir_builder *b, nir_tex_instr *tex, nir_def *coord,
                nir_def *offset, nir_def *is_min)
{
   unsigned num_comps = tex->def.num_components - tex->is_sparse;
   unsigned bit_size = tex->def.bit_size;
   nir_component_mask_t read_mask = nir_def_components_read(&tex->def);

   nir_def *chans[NIR_MAX_VEC_COMPONENTS];
   for (unsigned c = 0; c < num_comps; c++) {
      if (!(read_mask & BITFIELD_BIT(c))) {
         chans[c] = nir_undef(b, 1, bit_size);
         continue;
      }

      nir_def *texels = minmax_tex(b, tex, nir_texop_tg4, coord, NULL);
      nir_tex_instr *tg4 = nir_instr_as_tex(nir_def_instr(texels));
      tg4->component = c;
      if (offset)
         nir_tex_instr_add_src(tg4, nir_tex_src_offset, offset);

      nir_def *r = minmax_reduce2(b, nir_channels(b, texels, 0x3),
                                  nir_channels(b, texels, 0xc), is_min);
      r = minmax_reduce2(b, nir_channel(b, r, 0), nir_channel(b, r, 1), is_min);
      chans[c] = nir_f2fN(b, r, bit_size);
   }

   return nir_vec(b, chans, num_comps);
}

/* Sample every texel of the linear footprint at its centre, where the linear
 * filter returns that texel. The sampler still does the wrapping.
 * shortcut: a footprint across a cube edge takes the texels of the other face
 * up to half a texel off centre, fetch by face when an application needs it.
 */
static nir_def *
emit_minmax_taps(nir_builder *b, nir_tex_instr *tex, nir_def *coord,
                 nir_def *offset, nir_def *level, nir_def *samp_bias,
                 nir_def *is_min)
{
   const bool cube = tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE;
   const unsigned comps = tex->coord_components - tex->is_array;
   nir_def *size = minmax_tex(b, tex, nir_texop_txs, NULL, NULL);
   nir_def *uv = nir_trim_vector(b, coord, comps);
   nir_def *dir = NULL, *major = NULL;

   if (cube) {
      nir_def *abs = nir_fabs(b, uv);
      nir_def *max = nir_fmax(b, nir_channel(b, abs, 0),
                              nir_fmax(b, nir_channel(b, abs, 1),
                                       nir_channel(b, abs, 2)));
      major = nir_feq(b, abs, max);
      dir = nir_fdiv(b, uv, max);
      uv = nir_fadd_imm(b, nir_fmul_imm(b, dir, 0.5), 0.5);
      size = nir_replicate(b, nir_channel(b, size, 0), 3);
   } else {
      size = nir_trim_vector(b, size, comps);
   }
   size = nir_i2f32(b, nir_imax_imm(b, nir_ushr(b, size, level), 1));

   nir_def *first =
      nir_ffloor(b, nir_fadd_imm(b, nir_fmul(b, uv, size), -0.5));
   if (offset)
      first = nir_fadd(b, first, nir_i2f32(b, offset));

   /* The sampler adds its bias again. */
   nir_def *lod = nir_fsub(b, nir_i2f32(b, level), samp_bias);
   nir_def *acc = NULL;
   for (unsigned tap = 0; tap < 1u << comps; tap++) {
      nir_def *c[4];
      for (unsigned i = 0; i < comps; i++) {
         c[i] = nir_fdiv(b,
                         nir_fadd_imm(b, nir_channel(b, first, i),
                                      tap & BITFIELD_BIT(i) ? 1.5 : 0.5),
                         nir_channel(b, size, i));
         if (cube)
            c[i] = nir_bcsel(b, nir_channel(b, major, i),
                             nir_channel(b, dir, i),
                             nir_fadd_imm(b, nir_fmul_imm(b, c[i], 2.0), -1.0));
      }
      if (tex->is_array)
         c[comps] = nir_channel(b, coord, comps);

      nir_def *texel = minmax_tex(b, tex, nir_texop_txl,
                                  nir_vec(b, c, tex->coord_components), lod);
      acc = acc ? minmax_reduce2(b, acc, texel, is_min) : texel;
   }
   return nir_f2fN(
      b, nir_trim_vector(b, acc, tex->def.num_components - tex->is_sparse),
      tex->def.bit_size);
}

static bool
panvk_nir_lower_sampler_minmax(nir_shader *nir, const struct lower_desc_ctx *ctx)
{
   bool progress = false;

   nir_foreach_function_impl(impl, nir) {
      struct util_dynarray candidates;
      util_dynarray_init(&candidates, NULL);

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op != nir_texop_tex && tex->op != nir_texop_txb &&
                tex->op != nir_texop_txl && tex->op != nir_texop_txd)
               continue;
            if (tex->is_shadow)
               continue;
            if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
               continue;
            if (tex->sampler_dim != GLSL_SAMPLER_DIM_1D &&
                tex->sampler_dim != GLSL_SAMPLER_DIM_2D &&
                tex->sampler_dim != GLSL_SAMPLER_DIM_3D &&
                tex->sampler_dim != GLSL_SAMPLER_DIM_CUBE)
               continue;
            if (nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref) < 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_texture_deref) < 0 ||
                nir_tex_instr_src_index(tex, nir_tex_src_coord) < 0)
               continue;

            util_dynarray_append(&candidates, tex);
         }
      }

      if (util_dynarray_num_elements(&candidates, nir_tex_instr *) == 0) {
         util_dynarray_fini(&candidates);
         continue;
      }

      nir_builder b = nir_builder_create(impl);
      bool impl_progress = false;

      util_dynarray_foreach(&candidates, nir_tex_instr *, texp) {
         nir_tex_instr *tex = *texp;
         int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
         nir_deref_instr *samp_deref =
            nir_get_tex_deref(tex, nir_tex_src_sampler_deref);

         /* Check immutable samplers for compile-time fast path. */
         uint32_t set, binding, index_imm, max_idx;
         nir_def *index_ssa;
         get_resource_deref_binding(samp_deref, &set, &binding, &index_imm,
                                    &index_ssa, &max_idx);
         const struct panvk_descriptor_set_binding_layout *bind_layout =
            get_binding_layout(set, binding, ctx);

         int const_mode = -1; /* -1 = dynamic */
         const struct mali_sampler_packed *const_desc = NULL;
         if (bind_layout->immutable_samplers) {
            if (index_ssa == NULL) {
               const struct panvk_sampler *samp =
                  bind_layout->immutable_samplers[index_imm];
               if (samp) {
                  const_mode = (int)samp->vk.reduction_mode;
                  const_desc = &samp->descs[0];
               }
            } else {
               bool any_minmax = false;
               for (unsigned i = 0; i < bind_layout->desc_count; i++) {
                  const struct panvk_sampler *samp =
                     bind_layout->immutable_samplers[i];
                  if (samp && samp->vk.reduction_mode !=
                                 VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE) {
                     any_minmax = true;
                     break;
                  }
               }
               if (!any_minmax)
                  const_mode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
            }
         }

         if (const_mode == VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE)
            continue;

         b.cursor = nir_before_instr(&tex->instr);

         nir_def *coord = tex->src[coord_idx].src.ssa;
         int proj_idx = nir_tex_instr_src_index(tex, nir_tex_src_projector);
         if (proj_idx >= 0) {
            nir_def *inv_p = nir_frcp(&b, tex->src[proj_idx].src.ssa);
            unsigned spatial = tex->coord_components - (tex->is_array ? 1 : 0);
            nir_def *scaled = nir_fmul(&b, nir_trim_vector(&b, coord, spatial),
                                       inv_p);
            if (tex->is_array) {
               nir_def *elems[4];
               for (unsigned i = 0; i < spatial; i++)
                  elems[i] = nir_channel(&b, scaled, i);
               elems[spatial] = nir_channel(&b, coord, spatial);
               coord = nir_vec(&b, elems, tex->coord_components);
            } else {
               coord = scaled;
            }
         }

         /* Most devices never create a min/max sampler. Loading the sampler
          * for every read just to find that out costs up to 85% on v9. */
         nir_def *any_val = NULL;
         if (!const_desc) {
            nir_def *any =
               nir_channel(&b, load_sysval(&b, common, 32, sampler_minmax), 0);
            nir_push_if(&b, nir_ieq_imm(&b, any, 0));
            nir_tex_instr *orig =
               nir_instr_as_tex(nir_instr_clone(b.shader, &tex->instr));
            nir_builder_instr_insert(&b, &orig->instr);
            any_val = &orig->def;
            nir_push_else(&b, NULL);
         }

         /* LOD clamp and reduction mode, LOD bias. */
         nir_def *samp_w12 =
            const_desc ? nir_imm_ivec2(&b, const_desc->opaque[1],
                                       const_desc->opaque[2])
                       : load_resource_deref_desc(&b, samp_deref,
                                                  VK_DESCRIPTOR_TYPE_SAMPLER, 4,
                                                  2, 32, ctx);
         /* The compare function field holds the reduction mode, see
          * panvk_sampler_fill_desc().
          */
         nir_def *mode = nir_ubitfield_extract_imm(
            &b, nir_channel(&b, samp_w12, 0), 13, 3);
         nir_def *is_min =
            nir_ieq_imm(&b, mode, VK_SAMPLER_REDUCTION_MODE_MIN);
         nir_def *is_max =
            nir_ieq_imm(&b, mode, VK_SAMPLER_REDUCTION_MODE_MAX);

         nir_def *mm_val = NULL;
         nir_def *orig_val = NULL;
         nir_push_if(&b, nir_ior(&b, is_min, is_max));
         {
            nir_def *offset = nir_get_tex_src(tex, nir_tex_src_offset);
            nir_def *lod = nir_get_tex_src(tex, nir_tex_src_lod);
            const bool lod_is_zero =
               lod && nir_scalar_is_const(nir_get_scalar(lod, 0)) &&
               nir_scalar_as_float(nir_get_scalar(lod, 0)) == 0.0;
            nir_def *bias = nir_fmul_imm(
               &b,
               nir_i2f32(&b, nir_ibitfield_extract_imm(
                                &b, nir_channel(&b, samp_w12, 1), 0, 16)),
               1.0 / 256);

            if (lod_is_zero && (tex->sampler_dim == GLSL_SAMPLER_DIM_2D ||
                                tex->sampler_dim == GLSL_SAMPLER_DIM_CUBE)) {
               /* A gather reads level 0 only (v9 has no LOD for it). */
               mm_val = emit_minmax_tg4(&b, tex, coord, offset, is_min);
            } else {
               nir_def *level = minmax_level(&b, tex, coord, samp_w12, bias);
               mm_val = emit_minmax_taps(&b, tex, coord, offset, level, bias,
                                         is_min);
            }

            if (tex->is_sparse) {
               /* The residency code of the plain access: same texels. */
               nir_tex_instr *plain =
                  nir_instr_as_tex(nir_instr_clone(b.shader, &tex->instr));
               nir_builder_instr_insert(&b, &plain->instr);

               nir_def *comps[NIR_MAX_VEC_COMPONENTS];
               const unsigned n = tex->def.num_components;
               for (unsigned i = 0; i < n; i++)
                  comps[i] = nir_channel(&b, i < n - 1 ? mm_val : &plain->def, i);
               mm_val = nir_vec(&b, comps, n);
            }
         }
         nir_push_else(&b, NULL);
         {
            nir_tex_instr *orig =
               nir_instr_as_tex(nir_instr_clone(b.shader, &tex->instr));
            nir_builder_instr_insert(&b, &orig->instr);
            orig_val = &orig->def;
         }
         nir_pop_if(&b, NULL);
         nir_def *result = nir_if_phi(&b, mm_val, orig_val);
         if (!const_desc) {
            nir_pop_if(&b, NULL);
            result = nir_if_phi(&b, any_val, result);
         }

         nir_def_replace(&tex->def, result);
         impl_progress = true;
         progress = true;
      }

      util_dynarray_fini(&candidates);
      if (impl_progress)
         nir_progress(true, impl, nir_metadata_none);
   }

   return progress;
}
#endif

void
panvk_per_arch(nir_lower_descriptors)(
   nir_shader *nir, struct panvk_device *dev,
   const struct vk_pipeline_robustness_state *rs, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts,
   const struct vk_graphics_pipeline_state *state,
   struct panvk_shader_desc_info *desc_info)
{
   struct lower_desc_ctx ctx = {
      .stage = nir->info.stage,
      .add_bounds_checks =
         rs->storage_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
         rs->uniform_buffers !=
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
         rs->images != VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .null_descriptor_support = dev->vk.enabled_features.nullDescriptor,
   };
   bool progress = false;

#if PAN_ARCH < 9
   ctx.ubo_addr_format = nir_address_format_32bit_index_offset;
   ctx.ssbo_addr_format =
      rs->storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
         ? nir_address_format_64bit_bounded_global
         : nir_address_format_64bit_global_32bit_offset;
#else
   ctx.ubo_addr_format = nir_address_format_vec2_index_32bit_offset;
   ctx.ssbo_addr_format = nir_address_format_vec2_index_32bit_offset;
#endif

   ctx.ht = _mesa_hash_table_u64_create(NULL);
   assert(ctx.ht);

   for (uint32_t i = 0; i < set_layout_count; i++)
      ctx.set_layouts[i] = to_panvk_descriptor_set_layout(set_layouts[i]);

#if PAN_ARCH < 10
   if (dev->vk.enabled_features.samplerFilterMinmax) {
      NIR_PASS(_, nir, panvk_nir_lower_sampler_minmax, &ctx);
   }
#endif

#if PAN_ARCH < 9
   nir_shader_instructions_pass(nir, scan_direct_tex_access, nir_metadata_all,
                                &ctx);
   desc_info->direct_mask = ctx.direct_mask;
#endif

   NIR_PASS(progress, nir, nir_shader_instructions_pass,
            collect_instr_desc_access, nir_metadata_all, &ctx);
   if (!progress)
      goto out;

#if PAN_ARCH >= 9
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, lower_iubs_to_ubo_loads,
            nir_metadata_control_flow, &ctx);

   ctx.desc_info.num_varying_attr_descs = 0;
   /* We require Attribute Descriptors if we cannot use LD_VAR_BUF[_IMM] for
    * varyings. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      ctx.desc_info.num_varying_attr_descs =
         desc_info->fs_varying_attr_desc_count;
#endif
   create_copy_table(nir, &ctx);
   upload_shader_desc_info(dev, desc_info, &ctx.desc_info);

   NIR_PASS(progress, nir, nir_shader_instructions_pass,
            lower_descriptors_instr, nir_metadata_control_flow, &ctx);

out:
   _mesa_hash_table_u64_destroy(ctx.ht);

   if (nir->constant_data_size)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_load_constant,
               nir_metadata_control_flow, NULL);
}
