/*
 * Copyright (C) 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "bi_builder.h"
#include "va_compiler.h"

/* Valhall specific instruction selection optimizations */

static enum bi_opcode
va_op_add_imm(enum bi_opcode op)
{
   switch (op) {
   case BI_OPCODE_FADD_F32:
      return BI_OPCODE_FADD_IMM_F32;
   case BI_OPCODE_FADD_V2F16:
      return BI_OPCODE_FADD_IMM_V2F16;
   case BI_OPCODE_IADD_S32:
   case BI_OPCODE_IADD_U32:
      return BI_OPCODE_IADD_IMM_I32;
   case BI_OPCODE_IADD_V2S16:
   case BI_OPCODE_IADD_V2U16:
      return BI_OPCODE_IADD_IMM_V2I16;
   case BI_OPCODE_IADD_V4S8:
   case BI_OPCODE_IADD_V4U8:
      return BI_OPCODE_IADD_IMM_V4I8;
   default:
      return 0;
   }
}

static bool
va_is_add_imm(bi_instr *I, unsigned s)
{
   assert(s < I->nr_srcs);

   return I->src[s].swizzle == BI_SWIZZLE_H01 && !I->src[s].abs &&
          !I->src[s].neg && !I->clamp && !I->round;
}

static unsigned
va_choose_imm(bi_instr *I)
{
   for (unsigned i = 0; i < 2; ++i) {
      if (I->src[i].type == BI_INDEX_CONSTANT)
         return i;
   }

   return ~0;
}

/* Lower MOV.i32 #constant --> IADD_IMM.i32 0x0, #constant */
static void
va_lower_mov_imm(bi_instr *I)
{
   assert(I->nr_srcs == 1);

   if (I->src[0].type == BI_INDEX_CONSTANT) {
      bi_set_opcode(I, BI_OPCODE_IADD_IMM_I32);
      I->index = I->src[0].value;
      I->src[0] = bi_zero();
   }
}

void
va_fuse_add_imm(bi_instr *I)
{
   if (I->op == BI_OPCODE_MOV_I32) {
      va_lower_mov_imm(I);
      return;
   }

   /* If the instruction does some conversion depending on swizzle, we should
    * not touch it unless the swizzle is H01. */
   if (va_op_dest_modifier_does_convert(I->op) &&
       I->dest->swizzle != BI_SWIZZLE_H01)
      return;

   enum bi_opcode op = va_op_add_imm(I->op);
   if (!op)
      return;

   unsigned s = va_choose_imm(I);
   if (s > 1)
      return;
   if (!va_is_add_imm(I, 1 - s))
      return;

   bi_set_opcode(I, op);
   I->index = bi_apply_swizzle(I->src[s].value, I->src[s].swizzle);

   assert(!I->src[s].abs && "redundant .abs set");

   /* If the constant is negated, flip the sign bit */
   if (I->src[s].neg) {
      if (I->op == BI_OPCODE_FADD_IMM_F32)
         I->index ^= (1u << 31);
      else if (I->op == BI_OPCODE_FADD_IMM_V2F16)
         I->index ^= (1u << 31) | (1u << 15);
      else
         UNREACHABLE("unexpected .neg");
   }

   I->src[0] = I->src[1 - s];
   bi_drop_srcs(I, 1);
}

enum va_cmp_type {
   VA_CMP_TYPE_INVALID,
   VA_CMP_TYPE_F,
   VA_CMP_TYPE_S,
   VA_CMP_TYPE_U,
};

static enum bi_opcode
va_remap_logical_to_logical_cmp(enum bi_opcode op, enum va_cmp_type type)
{
   if (type == VA_CMP_TYPE_F) {
      switch (op) {
      case BI_OPCODE_LSHIFT_OR_I32:
         return BI_OPCODE_FCMP_OR_F32;
      case BI_OPCODE_LSHIFT_OR_V2I16:
         return BI_OPCODE_FCMP_OR_V2F16;
      case BI_OPCODE_LSHIFT_AND_I32:
         return BI_OPCODE_FCMP_AND_F32;
      case BI_OPCODE_LSHIFT_AND_V2I16:
         return BI_OPCODE_FCMP_AND_V2F16;
      default:
         return 0;
      }
   } else if (type == VA_CMP_TYPE_S) {
      switch (op) {
      case BI_OPCODE_LSHIFT_OR_I32:
         return BI_OPCODE_ICMP_OR_S32;
      case BI_OPCODE_LSHIFT_OR_V2I16:
         return BI_OPCODE_ICMP_OR_V2S16;
      case BI_OPCODE_LSHIFT_OR_V4I8:
         return BI_OPCODE_ICMP_OR_V4S8;
      case BI_OPCODE_LSHIFT_AND_I32:
         return BI_OPCODE_ICMP_AND_S32;
      case BI_OPCODE_LSHIFT_AND_V2I16:
         return BI_OPCODE_ICMP_AND_V2S16;
      case BI_OPCODE_LSHIFT_AND_V4I8:
         return BI_OPCODE_ICMP_AND_V4S8;
      default:
         return 0;
      }
   } else if (type == VA_CMP_TYPE_U) {
      switch (op) {
      case BI_OPCODE_LSHIFT_OR_I32:
         return BI_OPCODE_ICMP_OR_U32;
      case BI_OPCODE_LSHIFT_OR_V2I16:
         return BI_OPCODE_ICMP_OR_V2U16;
      case BI_OPCODE_LSHIFT_OR_V4I8:
         return BI_OPCODE_ICMP_OR_V4U8;
      case BI_OPCODE_LSHIFT_AND_I32:
         return BI_OPCODE_ICMP_AND_U32;
      case BI_OPCODE_LSHIFT_AND_V2I16:
         return BI_OPCODE_ICMP_AND_V2U16;
      case BI_OPCODE_LSHIFT_AND_V4I8:
         return BI_OPCODE_ICMP_AND_V4U8;
      default:
         return 0;
      }
   }

   assert(0 && "invalid va_cmp_type");
   return 0;
}

static bool
va_cmp_can_fuse(enum bi_opcode op)
{
   /* We only allow fusing with OR variants */
   switch (op) {
   case BI_OPCODE_FCMP_OR_F32:
   case BI_OPCODE_FCMP_OR_V2F16:
   case BI_OPCODE_ICMP_OR_S32:
   case BI_OPCODE_ICMP_OR_V2S16:
   case BI_OPCODE_ICMP_OR_V4S8:
   case BI_OPCODE_ICMP_OR_U32:
   case BI_OPCODE_ICMP_OR_V2U16:
   case BI_OPCODE_ICMP_OR_V4U8:
      return true;
   default:
      return false;
   }
}

static enum va_cmp_type
va_cmp_opcode_to_cmp_type(enum bi_opcode op)
{
   switch (op) {
   case BI_OPCODE_FCMP_AND_F32:
   case BI_OPCODE_FCMP_AND_V2F16:
   case BI_OPCODE_FCMP_OR_F32:
   case BI_OPCODE_FCMP_OR_V2F16:
      return VA_CMP_TYPE_F;
   case BI_OPCODE_ICMP_AND_S32:
   case BI_OPCODE_ICMP_AND_V2S16:
   case BI_OPCODE_ICMP_OR_S32:
   case BI_OPCODE_ICMP_OR_V2S16:
   case BI_OPCODE_ICMP_OR_V4S8:
      return VA_CMP_TYPE_S;
   case BI_OPCODE_ICMP_AND_U32:
   case BI_OPCODE_ICMP_AND_V2U16:
   case BI_OPCODE_ICMP_OR_U32:
   case BI_OPCODE_ICMP_OR_V2U16:
   case BI_OPCODE_ICMP_OR_V4U8:
      return VA_CMP_TYPE_U;
   default:
      return VA_CMP_TYPE_INVALID;
   }
}

/* LSHIFT_X_F32(FCMP_OR_F32(a, b, 0), FCMP_Y_F32(c, d, e), 0) -> FCMP_X_F32(a,
 * b, FCMP_Y_F32(c, d, e))) */
static bool
va_fuse_cmp(bi_context *ctx, bi_instr **lut, const BITSET_WORD *multiple,
            bi_instr *I)
{
   /* Expect SSA values on other sources */
   if (I->nr_srcs != 3 || !bi_is_ssa(I->src[0]) || !bi_is_ssa(I->src[1]))
      return false;

   bi_instr *src0_ins = lut[I->src[0].value];
   bi_instr *src1_ins = lut[I->src[1].value];

   /* %1 = FCMP(a, b)
    * %2 = LSHIFT_X(%1, %1, 0)
    * We cannot fold that.
    */
   if (src0_ins == src1_ins)
      return false;

   enum va_cmp_type cmp_type = va_cmp_opcode_to_cmp_type(src0_ins->op);

   /* Expect both side to use the same form type */
   if (cmp_type == VA_CMP_TYPE_INVALID ||
       cmp_type != va_cmp_opcode_to_cmp_type(src1_ins->op))
      return false;

   /* Expect both side to use the same result type */
   if (src0_ins->result_type != src1_ins->result_type)
      return false;

   /* Ensure we really have a LSHIFT that we can remap (so without shift) */
   if (!va_remap_logical_to_logical_cmp(I->op, cmp_type) ||
       I->src[0].swizzle != BI_SWIZZLE_H01 ||
       I->src[1].swizzle != BI_SWIZZLE_H01 ||
       !bi_is_zero(I->src[2]))
      return false;

   bi_instr *old_ins;
   bi_index src2;

   /* Try to fuse general case of LSHIFT_X_F32(FCMP_OR_F32(a, b, 0),
    * FCMP_Y_F32(c, d, e), 0), otherwise try to fuse LSHIFT_OR_F32(FCMP_Y_F32(c,
    * d, e), FCMP_OR_F32(a, b, 0), 0) */
   if (va_cmp_can_fuse(src0_ins->op) &&
       !BITSET_TEST(multiple, src0_ins->dest[0].value) &&
       bi_is_zero(src0_ins->src[2])) {
      old_ins = src0_ins;
      src2 = src1_ins->dest[0];
   } else if ((I->op == BI_OPCODE_LSHIFT_OR_I32 ||
               I->op == BI_OPCODE_LSHIFT_OR_V2I16) &&
              va_cmp_can_fuse(src1_ins->op) &&
              !BITSET_TEST(multiple, src1_ins->dest[0].value) &&
              bi_is_zero(src1_ins->src[2])) {
      old_ins = src1_ins;
      src2 = src0_ins->dest[0];
   } else {
      return false;
   }

   /* Replace old LSHIFT logic op with the CMP with correct logical op and
    * accumulate other src */
   bi_builder b = bi_init_builder(ctx, bi_before_instr(I));
   bi_instr *new_ins =
      bi_fcmp_or_f32_to(&b, I->dest[0], old_ins->src[0], old_ins->src[1], src2,
                        old_ins->cmpf, old_ins->result_type);
   bi_set_opcode(new_ins, va_remap_logical_to_logical_cmp(I->op, cmp_type));

   /* Remove the old instructions */
   lut[old_ins->dest[0].value] = NULL;
   lut[new_ins->dest[0].value] = new_ins;
   bi_remove_instruction(old_ins);
   bi_remove_instruction(I);
   return true;
}

static bool
va_propagate_replicate_wide(bi_context *ctx, bi_instr **lut, bi_instr *I)
{
   struct va_opcode_info info = valhall_opcodes[I->op];
   bool progress = false;

   bi_foreach_ssa_src(I, s) {
      if (!info.srcs[s].widen)
         continue;

      bi_index *src = &I->src[s];
      bi_instr *src_ins = lut[src->value];

      assert(src_ins && "src has no corresponding instruction");

      bi_index new_src = bi_null();
      unsigned tmp[4];

      /* If we have a MKVEC.v2i8 and current instruction only replicate, we
       * should propagate */
      if (src_ins->op == BI_OPCODE_MKVEC_V2I8 &&
          bi_swizzle_replicates_8(src->swizzle)) {
         bi_swizzle_to_byte_channels(src->swizzle, tmp);
         unsigned byte_idx = *tmp;

         /* In case of the top 16-bit, src2 contains the value we want without
          * any swizzles */
         if (byte_idx >= 2) {
            /* src2 should not have non identity swizzle */
            assert(src_ins->src[2].swizzle == BI_SWIZZLE_H01);

            new_src = src_ins->src[2];
            new_src.swizzle = BI_SWIZZLE_B0 + (byte_idx - 2);
         } else {
            new_src = src_ins->src[byte_idx];
         }
      }
      /* In case of 16-bit source, attempt to propagate trivial conversions from
         8-bit */
      else if (bi_swizzle_replicates_16(src->swizzle) &&
               !bi_swizzle_replicates_8(src->swizzle) &&
               ((src_ins->op == BI_OPCODE_V2S8_TO_V2S16 && info.is_signed) ||
                (src_ins->op == BI_OPCODE_V2U8_TO_V2U16 && !info.is_signed)) &&
               bi_swizzle_replicates_8(src_ins->src[0].swizzle)) {
         new_src = src_ins->src[0];
      }

      if (!bi_is_null(new_src)) {
         *src = new_src;
         progress = true;
      }
   }

   return progress;
}


/* Valhall v12-only exact 32-bit bitwise/shift/address peepholes.
 * Every rewrite is exact modulo 2^32 for all uint32_t inputs.
 */
static bool
va_src_clean_i32(bi_index s)
{
   return !s.neg && !s.abs && s.swizzle == BI_SWIZZLE_H01;
}

static bool
va_src_is_const_u32(bi_index s, uint32_t *out)
{
   if (s.type != BI_INDEX_CONSTANT || s.abs)
      return false;
   uint32_t v = bi_apply_swizzle(s.value, s.swizzle);
   if (s.neg)
      v = ~v;
   *out = v;
   return true;
}

static bi_index
va_shift_imm(uint32_t sh)
{
   bi_index s = bi_imm_u32(sh);
   s.swizzle = BI_SWIZZLE_B0000;
   return s;
}

static bool
va_src_is_shift_u32(bi_index s, uint32_t *out)
{
   if (s.type != BI_INDEX_CONSTANT || s.abs || s.neg)
      return false;
   if (s.swizzle == BI_SWIZZLE_H01) {
      if (s.value >= 32)
         return false;
      *out = s.value;
      return true;
   }
   unsigned chan = s.swizzle - BI_SWIZZLE_B0000;
   if (chan >= 4)
      return false;
   uint32_t v = (s.value >> (8 * chan)) & 0xffu;
   if (v >= 32)
      return false;
   *out = v;
   return true;
}

static bi_instr *
va_lut_get(bi_instr *const *lut, unsigned lut_cap, bi_index s)
{
   if (!bi_is_ssa(s) || s.value >= lut_cap)
      return NULL;
   return lut[s.value];
}

static void
va_lut_set(bi_instr **lut, unsigned lut_cap, bi_index d, bi_instr *ins)
{
   if (bi_is_ssa(d) && d.value < lut_cap)
      lut[d.value] = ins;
}

/* Match pure bitwise NOT: LSHIFT_OR.i32 dst, 0, ~x, any_shift. */
static bool
va_match_not_i32(const bi_instr *I, bi_index *out_x)
{
   if (!I || I->op != BI_OPCODE_LSHIFT_OR_I32 || I->not_result)
      return false;
   if (!bi_is_zero(I->src[0]) || !I->src[1].neg || I->src[1].abs)
      return false;
   if (I->src[1].swizzle != BI_SWIZZLE_H01)
      return false;
   if (I->src[1].type != BI_INDEX_NORMAL && I->src[1].type != BI_INDEX_CONSTANT)
      return false;
   bi_index x = I->src[1];
   x.neg = false;
   *out_x = x;
   return true;
}

/* Match logical left shift: (x << k), 0 <= k < 32. */
static bool
va_match_lshift_i32(const bi_instr *I, bi_index *out_x, uint32_t *out_k)
{
   if (!I || I->op != BI_OPCODE_LSHIFT_OR_I32 || I->not_result)
      return false;
   if (!bi_is_zero(I->src[1]) || I->src[1].neg)
      return false;
   if (!va_src_clean_i32(I->src[0]) || !va_src_is_shift_u32(I->src[2], out_k))
      return false;
   *out_x = I->src[0];
   return true;
}

/* Match logical right shift: (x >> k), 0 <= k < 32. */
static bool
va_match_rshift_u32(const bi_instr *I, bi_index *out_x, uint32_t *out_k)
{
   if (!I || I->op != BI_OPCODE_RSHIFT_OR_I32 || I->not_result || I->arithmetic)
      return false;
   if (!bi_is_zero(I->src[1]) || I->src[1].neg)
      return false;
   if (!va_src_clean_i32(I->src[0]) || !va_src_is_shift_u32(I->src[2], out_k))
      return false;
   *out_x = I->src[0];
   return true;
}

/* Match (x << sh) & mask with constant mask and constant shift < 32. */
static bool
va_match_lshift_and_const(const bi_instr *I, bi_index *out_x, uint32_t *out_mask,
                          uint32_t *out_sh)
{
   if (!I || I->op != BI_OPCODE_LSHIFT_AND_I32 || I->not_result)
      return false;
   if (!va_src_clean_i32(I->src[0]))
      return false;
   if (!va_src_is_const_u32(I->src[1], out_mask))
      return false;
   if (!va_src_is_shift_u32(I->src[2], out_sh))
      return false;
   *out_x = I->src[0];
   return true;
}

/* Match x + const (non-saturating, non-rounding). */
static bool
va_match_add_const(const bi_instr *I, bi_index *out_x, uint32_t *out_c)
{
   if (!I || I->dest_mod || I->round)
      return false;
   if (I->op == BI_OPCODE_IADD_IMM_I32 && va_src_clean_i32(I->src[0]) &&
       !bi_is_zero(I->src[0])) {
      *out_x = I->src[0];
      *out_c = I->index;
      return true;
   }
   if (I->op == BI_OPCODE_IADD_S32 || I->op == BI_OPCODE_IADD_U32) {
      if (va_src_clean_i32(I->src[0]) && va_src_is_const_u32(I->src[1], out_c)) {
         *out_x = I->src[0];
         return true;
      }
      if (va_src_clean_i32(I->src[1]) && va_src_is_const_u32(I->src[0], out_c)) {
         *out_x = I->src[1];
         return true;
      }
   }
   return false;
}

/* Match high part of bitfield split-and-shift: ((x >> k) << (k + j)) or
 * equivalent ((x << j) & (~0u << (k + j))). */
static bool
va_match_high_part(bi_instr *const *lut, unsigned lut_cap, bi_index s,
                   bi_index *out_x, uint32_t *out_k, uint32_t *out_j)
{
   if (!va_src_clean_i32(s))
      return false;
   bi_instr *ins = va_lut_get(lut, lut_cap, s);
   if (!ins)
      return false;

   bi_index t, x;
   uint32_t sh1, sh2, mask;

   /* Form 1: (x >> k) << (k + j) */
   if (va_match_lshift_i32(ins, &t, &sh2) &&
       va_match_rshift_u32(va_lut_get(lut, lut_cap, t), &x, &sh1) &&
       sh1 >= 1 && sh2 >= sh1 && sh2 < 32) {
      *out_x = x;
      *out_k = sh1;
      *out_j = sh2 - sh1;
      return true;
   }

   /* Form 2: (x << j) & (~0u << (k + j)) */
   if (va_match_lshift_and_const(ins, &x, &mask, &sh2) && sh2 < 31) {
      uint32_t inv = ~mask;
      if (inv != 0 && (inv & (inv + 1u)) == 0 && inv != UINT32_MAX) {
         uint32_t total = util_last_bit(inv);
         if (total > sh2 && total < 32) {
            *out_x = x;
            *out_k = total - sh2;
            *out_j = sh2;
            return true;
         }
      }
   }

   return false;
}

/* Match low part matching (x, k, j): ((x & ((1<<k)-1)) << j) or
 * ((x << j) & (((1<<k)-1) << j)). */
static bool
va_match_low_part(bi_instr *const *lut, unsigned lut_cap, bi_index s,
                  bi_index x, uint32_t k, uint32_t j)
{
   if (!va_src_clean_i32(s) || k == 0 || k + j >= 32)
      return false;
   bi_instr *ins = va_lut_get(lut, lut_cap, s);
   if (!ins)
      return false;

   uint32_t low_mask = (1u << k) - 1u;
   bi_index t, y;
   uint32_t m, sh;

   /* Form 1: (x & low_mask) << j */
   if (va_match_lshift_i32(ins, &t, &sh) && sh == j &&
       va_match_lshift_and_const(va_lut_get(lut, lut_cap, t), &y, &m, &sh) &&
       sh == 0 && m == low_mask && bi_is_equiv(x, y))
      return true;

   /* Form 2: (x << j) & (low_mask << j) */
   if (va_match_lshift_and_const(ins, &y, &m, &sh) &&
       sh == j && m == (low_mask << j) && bi_is_equiv(x, y))
      return true;

   /* Form 3: when j == 0, x & low_mask directly */
   if (j == 0 && va_match_lshift_and_const(ins, &y, &m, &sh) &&
       sh == 0 && m == low_mask && bi_is_equiv(x, y))
      return true;

   return false;
}

static bool
va_replace_with_instr(bi_instr **lut, unsigned lut_cap, bi_instr *old_I,
                      bi_instr *new_I)
{
   va_lut_set(lut, lut_cap, new_I->dest[0], new_I);
   bi_remove_instruction(old_I);
   return true;
}

static bool
va_v12_opt_bitwise(bi_context *ctx, bi_instr **lut, unsigned lut_cap, bi_instr *I)
{
   if (I->nr_dests != 1 || I->dest[0].type != BI_INDEX_NORMAL ||
       I->dest[0].swizzle != BI_SWIZZLE_H01)
      return false;

   bi_builder b = bi_init_builder(ctx, bi_before_instr(I));
   bi_index x, y;
   uint32_t k, k1, k2, j, m, c1, c2;

   /* 1a. Double-NOT: ~(~x) -> x */
   if (va_match_not_i32(I, &x) &&
       va_match_not_i32(va_lut_get(lut, lut_cap, x), &y)) {
      bi_instr *n = bi_mov_i32_to(&b, I->dest[0], y);
      return va_replace_with_instr(lut, lut_cap, I, n);
   }

   /* 1b. Fold ~x into B operand of shift-logic ops (uses hardware .not free). */
   if ((I->op == BI_OPCODE_LSHIFT_OR_I32 || I->op == BI_OPCODE_LSHIFT_AND_I32 ||
        I->op == BI_OPCODE_LSHIFT_XOR_I32 || I->op == BI_OPCODE_RSHIFT_OR_I32 ||
        I->op == BI_OPCODE_RSHIFT_AND_I32 || I->op == BI_OPCODE_RSHIFT_XOR_I32) &&
       !I->src[1].abs && I->src[1].swizzle == BI_SWIZZLE_H01 &&
       va_match_not_i32(va_lut_get(lut, lut_cap, I->src[1]), &y)) {
      if (y.type == BI_INDEX_CONSTANT) {
         uint32_t val = I->src[1].neg ? y.value : ~y.value;
         I->src[1] = bi_imm_u32(val);
      } else {
         y.neg = !I->src[1].neg;
         I->src[1] = y;
      }
      return true;
   }

   /* 2. Split-and-shift recombine:
    *    ((x >> k) << (k + j)) +/|/^ ((x & ((1<<k)-1)) << j) -> (x << j)
    */
   if ((I->op == BI_OPCODE_IADD_S32 || I->op == BI_OPCODE_IADD_U32 ||
        I->op == BI_OPCODE_LSHIFT_OR_I32 || I->op == BI_OPCODE_LSHIFT_XOR_I32) &&
       !I->dest_mod && !I->round) {
      bool is_add = (I->op == BI_OPCODE_IADD_S32 || I->op == BI_OPCODE_IADD_U32);
      bool ok_ops = is_add ||
                    (!I->src[1].neg && !I->src[1].abs &&
                     va_src_is_shift_u32(I->src[2], &k) && k == 0);
      if (ok_ops) {
         if (va_match_high_part(lut, lut_cap, I->src[0], &x, &k, &j) &&
             va_match_low_part(lut, lut_cap, I->src[1], x, k, j)) {
            bi_instr *n = (j == 0)
               ? bi_mov_i32_to(&b, I->dest[0], x)
               : bi_lshift_or_i32_to(&b, I->dest[0], x, bi_zero(), va_shift_imm(j));
            return va_replace_with_instr(lut, lut_cap, I, n);
         }
         if (va_match_high_part(lut, lut_cap, I->src[1], &x, &k, &j) &&
             va_match_low_part(lut, lut_cap, I->src[0], x, k, j)) {
            bi_instr *n = (j == 0)
               ? bi_mov_i32_to(&b, I->dest[0], x)
               : bi_lshift_or_i32_to(&b, I->dest[0], x, bi_zero(), va_shift_imm(j));
            return va_replace_with_instr(lut, lut_cap, I, n);
         }
      }
   }

   /* Left-shift chains on x << k2 */
   if (va_match_lshift_i32(I, &x, &k2) && k2 > 0) {
      bi_instr *x_ins = va_lut_get(lut, lut_cap, x);
      uint32_t sh_mid, c;

      /* 3. ((x >> k) & m) << k -> x & (m << k)  (3 -> 1) */
      if (va_match_lshift_and_const(x_ins, &y, &m, &sh_mid) && sh_mid == 0 &&
          va_match_rshift_u32(va_lut_get(lut, lut_cap, y), &x, &k1) &&
          k1 == k2) {
         bi_instr *n = bi_lshift_and_i32_to(&b, I->dest[0], x,
                                            bi_imm_u32(m << k1), va_shift_imm(0));
         return va_replace_with_instr(lut, lut_cap, I, n);
      }

      /* 4. (x >> k) << k -> x & (~0u << k)  (2 -> 1) */
      if (va_match_rshift_u32(x_ins, &y, &k1) && k1 == k2) {
         bi_instr *n = bi_lshift_and_i32_to(&b, I->dest[0], y,
                                            bi_imm_u32(~0u << k1), va_shift_imm(0));
         return va_replace_with_instr(lut, lut_cap, I, n);
      }

      /* 5. (x & m) << k -> (x << k) & (m << k)  (2 -> 1) */
      if (va_match_lshift_and_const(x_ins, &y, &m, &sh_mid) && sh_mid == 0) {
         bi_instr *n = bi_lshift_and_i32_to(&b, I->dest[0], y,
                                            bi_imm_u32(m << k2), va_shift_imm(k2));
         return va_replace_with_instr(lut, lut_cap, I, n);
      }

      /* 6. (x << k1) << k2 -> x << (k1 + k2) (or 0 if >= 32) */
      if (va_match_lshift_i32(x_ins, &y, &k1)) {
         unsigned total = k1 + k2;
         bi_instr *n = (total >= 32)
            ? bi_mov_i32_to(&b, I->dest[0], bi_zero())
            : bi_lshift_or_i32_to(&b, I->dest[0], y, bi_zero(), va_shift_imm(total));
         return va_replace_with_instr(lut, lut_cap, I, n);
      }

      /* 7. ((x >> k) + c) << k -> (x & (~0u << k)) + (c << k)  (3 -> 2) */
      if (va_match_add_const(x_ins, &y, &c) &&
          va_match_rshift_u32(va_lut_get(lut, lut_cap, y), &x, &k1) &&
          k1 == k2) {
         bi_index aligned = bi_lshift_and_i32(&b, x, bi_imm_u32(~0u << k1), va_shift_imm(0));
         va_lut_set(lut, lut_cap, aligned, bi_prev_op(I));
         bi_instr *n = bi_iadd_imm_i32_to(&b, I->dest[0], aligned, c << k1);
         return va_replace_with_instr(lut, lut_cap, I, n);
      }
   }

   /* 8. Fuse shift into LSHIFT_OR/AND/XOR(t, y, 0) where t = (x << k) */
   if ((I->op == BI_OPCODE_LSHIFT_OR_I32 || I->op == BI_OPCODE_LSHIFT_AND_I32 ||
        I->op == BI_OPCODE_LSHIFT_XOR_I32) &&
       !I->not_result && va_src_clean_i32(I->src[0]) &&
       va_src_is_shift_u32(I->src[2], &k2) && k2 == 0) {
      if (va_match_lshift_i32(va_lut_get(lut, lut_cap, I->src[0]), &x, &k1) && k1 > 0) {
         I->src[0] = x;
         I->src[2] = va_shift_imm(k1);
         return true;
      }
      if ((I->op == BI_OPCODE_LSHIFT_OR_I32 || I->op == BI_OPCODE_LSHIFT_XOR_I32) &&
          !I->src[1].neg && !I->src[1].abs && I->src[1].swizzle == BI_SWIZZLE_H01 &&
          va_match_lshift_i32(va_lut_get(lut, lut_cap, I->src[1]), &x, &k1) && k1 > 0) {
         bi_index other = I->src[0];
         I->src[0] = x;
         I->src[1] = other;
         I->src[2] = va_shift_imm(k1);
         return true;
      }
   }

   /* 9. Fold (x + c1) + c2 -> x + (c1 + c2) */
   if (va_match_add_const(I, &x, &c2) &&
       va_match_add_const(va_lut_get(lut, lut_cap, x), &y, &c1)) {
      bi_instr *n = (y.type == BI_INDEX_CONSTANT)
         ? bi_mov_i32_to(&b, I->dest[0], bi_imm_u32(y.value + c1 + c2))
         : bi_iadd_imm_i32_to(&b, I->dest[0], y, c1 + c2);
      return va_replace_with_instr(lut, lut_cap, I, n);
   }

   /* 10. (x + c1) & mask simplifications (exact mod 2^32). */
   if (va_match_lshift_and_const(I, &x, &m, &k) && k == 0 && m != 0 &&
       va_match_add_const(va_lut_get(lut, lut_cap, x), &y, &c1)) {
      unsigned top = util_last_bit(m);
      /* 10a. Low mask unaffected by aligned add: (x + 0xF0) & 0xC -> x & 0xC */
      if (top < 32 && (c1 & ((1u << top) - 1u)) == 0) {
         bi_instr *n = bi_lshift_and_i32_to(&b, I->dest[0], y, bi_imm_u32(m), va_shift_imm(0));
         return va_replace_with_instr(lut, lut_cap, I, n);
      }
      /* 10b. High-mask aligned add: (x + 0xF0) & ~3 -> (x & ~3) + 0xF0 */
      uint32_t inv = ~m;
      if (inv != 0 && (inv & (inv + 1u)) == 0 && inv != UINT32_MAX &&
          (c1 & inv) == 0) {
         bi_index aligned = bi_lshift_and_i32(&b, y, bi_imm_u32(m), va_shift_imm(0));
         va_lut_set(lut, lut_cap, aligned, bi_prev_op(I));
         bi_instr *n = bi_iadd_imm_i32_to(&b, I->dest[0], aligned, c1);
         return va_replace_with_instr(lut, lut_cap, I, n);
      }
   }

   /* 11. Reassociate (x + c1) + (x & mask) -> (x + (x & mask)) + c1
    *     so CSE shares (x + (x & mask)) across multiple offsets of x. */
   if ((I->op == BI_OPCODE_IADD_S32 || I->op == BI_OPCODE_IADD_U32) &&
       !I->dest_mod && !I->round &&
       va_src_clean_i32(I->src[0]) && va_src_clean_i32(I->src[1])) {
      for (int side = 0; side < 2; ++side) {
         bi_instr *add_ins = va_lut_get(lut, lut_cap, I->src[side]);
         bi_instr *and_ins = va_lut_get(lut, lut_cap, I->src[1 - side]);
         uint32_t sh;
         bi_index a_x;
         if (va_match_add_const(add_ins, &x, &c1) &&
             va_match_lshift_and_const(and_ins, &a_x, &m, &sh) &&
             sh == 0 && bi_is_equiv(x, a_x)) {
            bi_index sum = bi_iadd_s32(&b, x, I->src[1 - side], false);
            va_lut_set(lut, lut_cap, sum, bi_prev_op(I));
            bi_instr *n = bi_iadd_imm_i32_to(&b, I->dest[0], sum, c1);
            return va_replace_with_instr(lut, lut_cap, I, n);
         }
      }
   }

   /* 12. x - (x & m) -> x & ~m  and  (a + b) - (b & m) -> a + (b & ~m) */
   if ((I->op == BI_OPCODE_ISUB_S32 || I->op == BI_OPCODE_ISUB_U32) &&
       !I->dest_mod && !I->round &&
       va_src_clean_i32(I->src[0]) && va_src_clean_i32(I->src[1])) {
      bi_instr *and_ins = va_lut_get(lut, lut_cap, I->src[1]);
      if (and_ins && and_ins->op == BI_OPCODE_LSHIFT_AND_I32 && !and_ins->not_result &&
          va_src_clean_i32(and_ins->src[0]) && !and_ins->src[1].abs &&
          and_ins->src[1].swizzle == BI_SWIZZLE_H01 &&
          va_src_is_shift_u32(and_ins->src[2], &k) && k == 0 &&
          (and_ins->src[1].type == BI_INDEX_NORMAL ||
           and_ins->src[1].type == BI_INDEX_CONSTANT)) {
         bi_index mask = and_ins->src[1];
         if (mask.type == BI_INDEX_CONSTANT)
            mask = bi_imm_u32(mask.neg ? mask.value : ~mask.value);
         else
            mask.neg = !mask.neg;

         if (bi_is_equiv(I->src[0], and_ins->src[0])) {
            bi_instr *n = bi_lshift_and_i32_to(&b, I->dest[0], I->src[0], mask, va_shift_imm(0));
            return va_replace_with_instr(lut, lut_cap, I, n);
         }
         bi_instr *add_ins = va_lut_get(lut, lut_cap, I->src[0]);
         if (add_ins && (add_ins->op == BI_OPCODE_IADD_S32 || add_ins->op == BI_OPCODE_IADD_U32) &&
             !add_ins->dest_mod && !add_ins->round &&
             va_src_clean_i32(add_ins->src[0]) && va_src_clean_i32(add_ins->src[1])) {
            bi_index other = bi_null();
            if (bi_is_equiv(add_ins->src[1], and_ins->src[0]))
               other = add_ins->src[0];
            else if (bi_is_equiv(add_ins->src[0], and_ins->src[0]))
               other = add_ins->src[1];
            if (!bi_is_null(other)) {
               bi_index masked = bi_lshift_and_i32(&b, and_ins->src[0], mask, va_shift_imm(0));
               va_lut_set(lut, lut_cap, masked, bi_prev_op(I));
               bi_instr *n = bi_iadd_s32_to(&b, I->dest[0], other, masked, false);
               return va_replace_with_instr(lut, lut_cap, I, n);
            }
         }
      }
   }

   return false;
}

static void
va_v12_optimize_bitwise(bi_context *ctx)
{
   unsigned cap = ctx->ssa_alloc + 256;
   bi_instr **lut = rzalloc_array(ctx, bi_instr *, cap);
   if (!lut)
      return;

   bi_foreach_instr_global(ctx, I) {
      bi_foreach_dest(I, d) {
         va_lut_set(lut, cap, I->dest[d], I);
      }
   }

   bool any_change = false;
   for (unsigned iter = 0; iter < 4; ++iter) {
      bool changed = false;
      bi_foreach_instr_global_safe(ctx, I) {
         if (va_v12_opt_bitwise(ctx, lut, cap, I)) {
            changed = true;
            any_change = true;
         }
      }
      if (!changed)
         break;
      if (ctx->ssa_alloc >= cap) {
         unsigned new_cap = ctx->ssa_alloc + 256;
         bi_instr **nlut = rzalloc_array(ctx, bi_instr *, new_cap);
         if (!nlut)
            break;
         memcpy(nlut, lut, cap * sizeof(*lut));
         ralloc_free(lut);
         lut = nlut;
         cap = new_cap;
      }
   }

   if (any_change) {
      /* Propagate only clean SSA-to-SSA MOV_I32 without running
       * bi_opt_copy_prop (whose bi_opt_byte_prop can re-synthesize
       * MKVEC.v4i8 after bi_lower_mkvec_swz has already run).
       */
      unsigned nssa = ctx->ssa_alloc;
      bi_index *repl = rzalloc_array(ctx, bi_index, nssa);
      if (repl) {
         bool any_mov = false;
         bi_foreach_instr_global(ctx, I) {
            if (I->op == BI_OPCODE_MOV_I32 && I->nr_srcs == 1 &&
                bi_is_ssa(I->dest[0]) && I->dest[0].value < nssa &&
                bi_is_ssa(I->src[0]) && I->src[0].value < nssa &&
                I->src[0].offset == 0 && va_src_clean_i32(I->src[0])) {
               repl[I->dest[0].value] = I->src[0];
               any_mov = true;
            }
         }
         if (any_mov) {
            bi_foreach_instr_global(ctx, I) {
               bi_foreach_src(I, s) {
                  bi_index orig = I->src[s];
                  if (!bi_is_ssa(orig) || orig.offset != 0 ||
                      orig.value >= nssa || bi_is_null(repl[orig.value]))
                     continue;
                  bi_index cur = orig;
                  for (unsigned hop = 0; hop < 16; ++hop) {
                     if (!bi_is_ssa(cur) || cur.value >= nssa ||
                         bi_is_null(repl[cur.value]))
                        break;
                     cur = repl[cur.value];
                  }
                  I->src[s].value = cur.value;
               }
            }
         }
         ralloc_free(repl);
      }
      bi_opt_dce(ctx, false);
   }

   ralloc_free(lut);
}

static void
va_optimize_forward(bi_context *ctx)
{
   bool progress;

   do {
      progress = false;

      unsigned count = ctx->ssa_alloc;
      bi_instr **lut = rzalloc_array(ctx, bi_instr *, count);
      bi_instr **uses = rzalloc_array(ctx, bi_instr *, count);
      BITSET_WORD *multiple = BITSET_RZALLOC(ctx, count);

      if (!lut || !uses || !multiple)
         goto out;

      /* Record usage across blocks */
      bi_foreach_block(ctx, block) {
         bi_foreach_instr_in_block(block, I) {
            bi_foreach_dest(I, d) {
               lut[I->dest[d].value] = I;
            }

            bi_foreach_ssa_src(I, s) {
               bi_record_use(uses, multiple, I, s);
            }
         }
      }

      bi_foreach_instr_global_safe(ctx, I) {
         progress |= va_propagate_replicate_wide(ctx, lut, I);
         progress |= va_fuse_cmp(ctx, lut, multiple, I);
      }

   out:
      ralloc_free(uses);
      ralloc_free(lut);
      ralloc_free(multiple);
   } while (progress);
}

void
va_optimize(bi_context *ctx)
{
   bi_foreach_instr_global(ctx, I) {
      va_fuse_add_imm(I);
   }

   va_optimize_forward(ctx);
   if (ctx->arch >= 10)
      va_v12_optimize_bitwise(ctx);
}
