/*
 * Copyright 2025 Arm Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "compiler.h"

struct lower_spill_ctx {
   bi_context *shader;
   uint32_t *sizes;
   /* If bi_index::memory, tls_loc[idx.value] is valid. */
   uint32_t *tls_loc;
   /* Bytes of spill memory used so far. */
   uint32_t spill_count;
};

static void
lower_memmov(struct lower_spill_ctx* ctx, bi_instr *I, uint32_t tls_base)
{
   assert(I->op == BI_OPCODE_MEMMOV);
   assert(I->nr_srcs == 1 && I->nr_dests == 1);
   assert(I->src[0].memory || I->dest[0].memory);

   bi_builder b = bi_init_builder(ctx->shader, bi_before_instr(I));

   bi_index src = I->src[0];
   bi_index dst = I->dest[0];

   if (I->src[0].memory) {
      unsigned offset = ctx->tls_loc[src.value];
      unsigned bits = ctx->sizes[src.value] * 32;
      assert(bits <= 128);
      bi_load_tl(&b, bits, dst, tls_base + offset);
   } else {
      unsigned offset = ctx->tls_loc[dst.value];
      unsigned bits = ctx->sizes[dst.value] * 32;
      assert(bits <= 128);
      bi_store_tl(&b, bits, src, tls_base + offset);
   }

   bi_remove_instruction(I);
}

/* For vector phis, bi_out_of_ssa expects the width in bi_instr::table. */
static void
lower_phi_size(struct lower_spill_ctx *ctx, bi_instr *I)
{
   assert(I->op == BI_OPCODE_PHI);
   assert(I->nr_dests == 1);

#ifndef NDEBUG
   /* Sanity check. */

   unsigned words = 1;
   words = MAX2(words, ctx->sizes[I->dest[0].value]);

   bi_foreach_ssa_src(I, s)
      words = MAX2(words, ctx->sizes[I->src[s].value]);

   assert(words == ctx->sizes[I->dest[0].value]);
#endif

   I->table = ctx->sizes[I->dest[0].value];
   assert(I->table <= 4);
}

static void
lower_mem_phi(struct lower_spill_ctx *ctx, bi_instr *I, uint32_t tls_base)
{
   assert(I->op == BI_OPCODE_PHI);
   assert(I->nr_dests == 1);

   /* PHIs get lowered in bi_out_of_ssa, which expects memory operands to
    * provide the actual TLS offset as bi_index::value.
    */

   if (I->dest[0].memory) {
      const bi_index dst = I->dest[0];
      I->dest[0].value = tls_base + ctx->tls_loc[dst.value];
   }

   bi_foreach_src(I, s) {
      const bi_index src = I->src[s];
      if (!src.memory)
         continue;

      assert(ctx->tls_loc[src.value] != UINT32_MAX && "Undefined source");
      I->src[s].value = tls_base + ctx->tls_loc[src.value];
   }
}

static void
assign_tls_locations(struct lower_spill_ctx *ctx, uint32_t tls_base)
{
   bool pack = ctx->shader->arch >= 10 && !(tls_base & 15);
   unsigned count[5] = {0};

   bi_foreach_instr_global(ctx->shader, I) {
      /* Out of SSA, a memory phi reads the width of its destination. */
      if (pack && I->op == BI_OPCODE_PHI) {
         bi_foreach_ssa_src(I, s) {
            if (I->src[s].memory &&
                ctx->sizes[I->src[s].value] != ctx->sizes[I->dest[0].value])
               pack = false;
         }
      }

      bi_foreach_ssa_dest(I, d) {
         bi_index dst = I->dest[d];
         if (!dst.memory)
            continue;

         assert(I->op == BI_OPCODE_MEMMOV || I->op == BI_OPCODE_PHI);
         assert(ctx->tls_loc[dst.value] == UINT32_MAX && "Broken SSA");

         unsigned size = ctx->sizes[dst.value];
         unsigned alignment = (size <= 1) ? 4 : (size == 2) ? 8 : 16;

         ctx->spill_count = ALIGN_POT(ctx->spill_count, alignment);
         ctx->tls_loc[dst.value] = ctx->spill_count;
         ctx->spill_count += 4 * size;

         if (pack) {
            if (size && size < ARRAY_SIZE(count))
               count[size]++;
            else
               pack = false;
         }
      }
   }

   if (!pack)
      return;

   /* Valhall packed TLS accesses cannot straddle a 16-byte line.
    * Lay out vec4 and vec3 first, then pairs, then scalars. Each vec3
    * can also accommodate one scalar at byte 12. Keep the old offsets
    * unless this saves at least one line after RA rounds up the size.
    */
   unsigned next[5] = {0};
   next[3] = 16 * count[4];
   next[2] = next[3] + 16 * count[3];
   next[1] = next[2] + 8 * count[2];
   unsigned scalars = count[1] - MIN2(count[1], count[3]);
   if (ALIGN_POT(next[1] + 4 * scalars, 16) >= ALIGN_POT(ctx->spill_count, 16))
      return;

   unsigned hole = next[3] + 12;
   const unsigned hole_end = next[2];
   ctx->spill_count = 0;

   bi_foreach_instr_global(ctx->shader, I) {
      bi_foreach_ssa_dest(I, d) {
         bi_index dst = I->dest[d];
         if (!dst.memory)
            continue;

         unsigned size = ctx->sizes[dst.value];
         unsigned offset;
         if (size == 1 && hole < hole_end) {
            offset = hole;
            hole += 16;
         } else {
            offset = next[size];
            next[size] += size == 3 ? 16 : 4 * size;
         }

         ctx->tls_loc[dst.value] = offset;
         ctx->spill_count = MAX2(ctx->spill_count, offset + 4 * size);
      }
   }
}

/* SSA spilling materializes constant phi inputs into private memory.
 * Out-of-SSA can emit the same literal directly on the incoming edge.
 * Restrict this to single-use scalar chains so both producers disappear.
 */
static void
remat_phi_literals(bi_context *ctx, const uint32_t *sizes, void *memctx)
{
   bi_instr **defs = rzalloc_array(memctx, bi_instr *, ctx->ssa_alloc);
   unsigned *uses = rzalloc_array(memctx, unsigned, ctx->ssa_alloc);
   bi_index zero = bi_fau(BIR_FAU_IMMEDIATE, false);

   bi_foreach_instr_global(ctx, I) {
      bi_foreach_ssa_dest(I, d)
         defs[I->dest[d].value] = I;
      bi_foreach_ssa_src(I, s)
         uses[I->src[s].value]++;
   }

   bi_foreach_block(ctx, block) {
      bi_foreach_instr_in_block(block, I) {
         if (I->op != BI_OPCODE_PHI)
            break;
         if (sizes[I->dest[0].value] != 1)
            continue;

         bi_foreach_ssa_src(I, s) {
            bi_index src = I->src[s];
            bi_instr *store = defs[src.value];
            if (!src.memory || uses[src.value] != 1 || !store ||
                store->op != BI_OPCODE_MEMMOV ||
                !bi_is_value_equiv(src, store->dest[0]))
               continue;

            bi_index val = store->src[0];
            if (val.type != BI_INDEX_NORMAL || val.memory || uses[val.value] != 1)
               continue;

            bi_instr *imm = defs[val.value];
            if (!imm || imm->patch_imm_const_offset ||
                imm->op != BI_OPCODE_IADD_IMM_I32 ||
                !bi_is_value_equiv(imm->src[0], zero) ||
                !bi_is_value_equiv(val, imm->dest[0]))
               continue;

            I->src[s] = bi_imm_u32(imm->index);
            bi_remove_instruction(store);
            bi_remove_instruction(imm);
         }
      }
   }
}

unsigned
bi_lower_spill(bi_context* ctx, uint32_t tls_base) {
   void* memctx = ralloc_context(NULL);

   uint32_t *sizes = rzalloc_array(memctx, uint32_t, ctx->ssa_alloc);
   uint32_t *tls_loc = ralloc_array(memctx, uint32_t, ctx->ssa_alloc);
   memset(tls_loc, 0xff, sizeof(uint32_t) * ctx->ssa_alloc);

   bi_record_sizes(ctx, sizes);
   if (ctx->arch == 12)
      remat_phi_literals(ctx, sizes, memctx);

   struct lower_spill_ctx lctx = {
      .shader = ctx,
      .sizes = sizes,
      .tls_loc = tls_loc,
      .spill_count = 0,
   };

   assign_tls_locations(&lctx, tls_base);

   /* Before adding SSA values, lower phi sizes. */
   bi_foreach_instr_global_safe(ctx, I) {
      if (I->op == BI_OPCODE_PHI)
         lower_phi_size(&lctx, I);
   }

   bi_foreach_instr_global_safe(ctx, I) {
      switch (I->op) {
      case BI_OPCODE_MEMMOV:
         lower_memmov(&lctx, I, tls_base);
         break;
      case BI_OPCODE_PHI:
         lower_mem_phi(&lctx, I, tls_base);
         break;
      default:
         break;
      }
   }

   ralloc_free(memctx);

   return lctx.spill_count;
}
