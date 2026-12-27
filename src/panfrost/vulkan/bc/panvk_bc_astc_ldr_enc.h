/*
 * Copyright 2026 PanVK-kbase contributors
 * SPDX-License-Identifier: MIT
 *
 * ASTC 4x4 LDR block encoder for the BC7 shadow, included by
 * panvk_bc_bc7.comp -DPANVK_BC_ASTC.
 *
 * Input: ldr_tx[], the 8-bit RGBA texels of the exact BC7 decode, and the
 * subset shape of the BC7 block. Output: ldr_blk.
 *
 * Block layouts (4x4 weight grid, direct endpoints):
 *   0 RGB,  1 partition,  QUANT_12 weights, QUANT_256 endpoints
 *   1 RGB,  2 partitions, QUANT_4 weights,  QUANT_40 endpoints
 *   2 RGBA, 1 partition,  QUANT_8 weights,  QUANT_192 endpoints
 *   3 RGBA, 1 partition,  alpha weights of its own, QUANT_4, QUANT_48
 * Endpoints lie on the principal axis and are refined once by least squares;
 * the layout with the least squared error wins. Texels are read from scratch
 * memory in rows of four and all other state is packed, so that nothing
 * spills: that decides the speed of this shader.
 */

uvec4 ldr_tx[4]; /* rows of packed RGBA8 */
uvec4 ldr_blk;

/* ISE trit block of (t0..t4), index t4 * 81 + t3 * 27 + t2 * 9 + t1 * 3 + t0. */
const int LDR_TRITS[243] = int[](
   0, 1, 2, 4, 5, 6, 8, 9, 10, 16, 17, 18, 20, 21, 22, 24,
   25, 26, 3, 7, 15, 19, 23, 27, 12, 13, 14, 32, 33, 34, 36, 37,
   38, 40, 41, 42, 48, 49, 50, 52, 53, 54, 56, 57, 58, 35, 39, 47,
   51, 55, 59, 44, 45, 46, 64, 65, 66, 68, 69, 70, 72, 73, 74, 80,
   81, 82, 84, 85, 86, 88, 89, 90, 67, 71, 79, 83, 87, 91, 76, 77,
   78, 128, 129, 130, 132, 133, 134, 136, 137, 138, 144, 145, 146, 148, 149, 150,
   152, 153, 154, 131, 135, 143, 147, 151, 155, 140, 141, 142, 160, 161, 162, 164,
   165, 166, 168, 169, 170, 176, 177, 178, 180, 181, 182, 184, 185, 186, 163, 167,
   175, 179, 183, 187, 172, 173, 174, 192, 193, 194, 196, 197, 198, 200, 201, 202,
   208, 209, 210, 212, 213, 214, 216, 217, 218, 195, 199, 207, 211, 215, 219, 204,
   205, 206, 96, 97, 98, 100, 101, 102, 104, 105, 106, 112, 113, 114, 116, 117,
   118, 120, 121, 122, 99, 103, 111, 115, 119, 123, 108, 109, 110, 224, 225, 226,
   228, 229, 230, 232, 233, 234, 240, 241, 242, 244, 245, 246, 248, 249, 250, 227,
   231, 239, 243, 247, 251, 236, 237, 238, 28, 29, 30, 60, 61, 62, 92, 93,
   94, 156, 157, 158, 188, 189, 190, 220, 221, 222, 31, 63, 127, 159, 191, 255,
   252, 253, 254
);
/* ISE quint block of (q0, q1, q2), index q2 * 25 + q1 * 5 + q0. */
const int LDR_QUINTS[125] = int[](
   0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 24,
   25, 26, 27, 28, 5, 13, 21, 29, 6, 32, 33, 34, 35, 36, 40, 41,
   42, 43, 44, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60, 37, 45, 53,
   61, 14, 64, 65, 66, 67, 68, 72, 73, 74, 75, 76, 80, 81, 82, 83,
   84, 88, 89, 90, 91, 92, 69, 77, 85, 93, 22, 96, 97, 98, 99, 100,
   104, 105, 106, 107, 108, 112, 113, 114, 115, 116, 120, 121, 122, 123, 124, 101,
   109, 117, 125, 30, 102, 103, 70, 71, 38, 110, 111, 78, 79, 46, 118, 119,
   86, 87, 54, 126, 127, 94, 95, 62, 39, 47, 55, 63, 7
);
/* ISE code of the QUANT_40/48/192 level nearest to an 8-bit endpoint, four per
 * word. */
const uint LDR_NEAR40[64] = uint[](
   0x00000000u, 0x08080808u, 0x10100808u, 0x10101010u, 0x18181810u, 0x20181818u,
   0x20202020u, 0x02022020u, 0x02020202u, 0x0a0a0a0au, 0x120a0a0au, 0x12121212u,
   0x1a1a1a12u, 0x1a1a1a1au, 0x22222222u, 0x04042222u, 0x04040404u, 0x0c0c0c04u,
   0x140c0c0cu, 0x14141414u, 0x1c1c1414u, 0x1c1c1c1cu, 0x24242424u, 0x06242424u,
   0x06060606u, 0x0e0e0e06u, 0x0e0e0e0eu, 0x16161616u, 0x1e1e1616u, 0x1e1e1e1eu,
   0x2626261eu, 0x26262626u, 0x27272727u, 0x27272727u, 0x1f1f1f1fu, 0x17171f1fu,
   0x17171717u, 0x0f0f0f17u, 0x070f0f0fu, 0x07070707u, 0x25250707u, 0x25252525u,
   0x1d1d1d1du, 0x151d1d1du, 0x15151515u, 0x0d0d0d15u, 0x0d0d0d0du, 0x05050505u,
   0x23230505u, 0x23232323u, 0x1b1b1b23u, 0x131b1b1bu, 0x13131313u, 0x0b0b1313u,
   0x0b0b0b0bu, 0x03030303u, 0x21030303u, 0x21212121u, 0x19191921u, 0x19191919u,
   0x11111111u, 0x09091111u, 0x09090909u, 0x01010109u
);
const uint LDR_NEAR48[64] = uint[](
   0x10000000u, 0x10101010u, 0x20202010u, 0x02022020u, 0x12020202u, 0x12121212u,
   0x22222212u, 0x04042222u, 0x04040404u, 0x14141414u, 0x24242414u, 0x06062424u,
   0x06060606u, 0x16161616u, 0x26262616u, 0x08262626u, 0x08080808u, 0x18181818u,
   0x28281818u, 0x0a282828u, 0x0a0a0a0au, 0x1a1a1a1au, 0x2a2a1a1au, 0x0c2a2a2au,
   0x0c0c0c0cu, 0x1c1c1c0cu, 0x2c2c1c1cu, 0x0e2c2c2cu, 0x0e0e0e0eu, 0x1e1e1e0eu,
   0x2e2e1e1eu, 0x2e2e2e2eu, 0x2f2f2f2fu, 0x1f1f2f2fu, 0x1f1f1f1fu, 0x0f0f0f0fu,
   0x2d2d2d0fu, 0x1d1d2d2du, 0x1d1d1d1du, 0x0d0d0d0du, 0x2b2b2b0du, 0x1b2b2b2bu,
   0x1b1b1b1bu, 0x0b0b0b0bu, 0x2929290bu, 0x19292929u, 0x19191919u, 0x09090909u,
   0x27270909u, 0x17272727u, 0x17171717u, 0x07070717u, 0x25250707u, 0x15252525u,
   0x15151515u, 0x05050515u, 0x23230505u, 0x23232323u, 0x13131313u, 0x03030313u,
   0x21210303u, 0x21212121u, 0x11111111u, 0x01010111u
);
const uint LDR_NEAR192[64] = uint[](
   0x80804000u, 0x82824202u, 0x84844404u, 0x86864606u, 0x88884808u, 0x8a8a4a0au,
   0x8c8c4c0cu, 0x8e8e4e0eu, 0x90905010u, 0x92925212u, 0x94945414u, 0x96965616u,
   0x98985818u, 0x9a9a5a1au, 0x9c9c5c1cu, 0x9e9e5e1eu, 0xa0a06020u, 0xa2a26222u,
   0xa4a46424u, 0xa6a66626u, 0xa8a86828u, 0xaaaa6a2au, 0xacac6c2cu, 0xaeae6e2eu,
   0xb0b07030u, 0xb2b27232u, 0xb4b47434u, 0xb6b67636u, 0xb8b87838u, 0xbaba7a3au,
   0xbcbc7c3cu, 0xbebe7e3eu, 0x3f7fbfbfu, 0x3d7dbd3fu, 0x3b7bbb3du, 0x3979b93bu,
   0x3777b739u, 0x3575b537u, 0x3373b335u, 0x3171b133u, 0x2f6faf31u, 0x2d6dad2fu,
   0x2b6bab2du, 0x2969a92bu, 0x2767a729u, 0x2565a527u, 0x2363a325u, 0x2161a123u,
   0x1f5f9f21u, 0x1d5d9d1fu, 0x1b5b9b1du, 0x1959991bu, 0x17579719u, 0x15559517u,
   0x13539315u, 0x11519113u, 0x0f4f8f11u, 0x0d4d8d0fu, 0x0b4b8b0du, 0x0949890bu,
   0x07478709u, 0x05458507u, 0x03438305u, 0x01418103u
);
/* BC7 two-subset shape: ASTC partition seed | its texel mask << 16. */
const uint LDR_PART2[64] = uint[](
   0xcccc001cu, 0x88880014u, 0x11110010u, 0xecc8001du, 0x377f005bu, 0xfeec0009u,
   0x0137006bu, 0x137f0048u, 0xc8000095u, 0x001300ccu, 0xfe800032u, 0x17ff0072u,
   0x001701f0u, 0x00ff0011u, 0xfff0004eu, 0x0fff0027u, 0x00ef03e1u, 0xff7100fcu,
   0x8eff033cu, 0x08ce002bu, 0x008c009cu, 0x73100074u, 0xceff00d2u, 0x733101dcu,
   0x088c0111u, 0xceef02acu, 0x66660167u, 0xcd93009fu, 0xe8130031u, 0xf00f00f6u,
   0x708e0125u, 0x46660063u, 0x555500c3u, 0x0f0f02b6u, 0xed8103c6u, 0xc933000eu,
   0xc3f103aau, 0xa2450223u, 0xe8680382u, 0xdbb702c9u, 0x88110155u, 0x134800aeu,
   0xcd93009fu, 0x3ffc02dau, 0x4892032bu, 0x3c03012eu, 0x648902d7u, 0x02400090u,
   0x00700146u, 0x00ec004cu, 0x0ec001a2u, 0xdddf028fu, 0x36c9020cu, 0x836c03beu,
   0xc4f902d4u, 0x9cee0073u, 0xecc901d7u, 0x9cee0073u, 0x7ec10017u, 0x00f700cfu,
   0x310f0242u, 0x0fc803c4u, 0x888b0019u, 0x11fd00e7u
);

/* Endpoint v (0..255) as an ISE code of the layout. */
int
ldr_code(int lay, int v)
{
   int w = v >> 2;
   uint x;
   if (lay == 0)
      return v;
   if (lay == 1)
      x = LDR_NEAR40[w];
   else if (lay == 2)
      x = LDR_NEAR192[w];
   else
      x = LDR_NEAR48[w];
   return int((x >> (8 * (v & 3))) & 0xffu);
}

/* 8-bit values of ISE codes (ASTC colour endpoint unquantization). */
ivec4
ldr_unquant(int lay, ivec4 code)
{
   if (lay == 0)
      return code;
   int n = lay == 1 ? 3 : (lay == 2 ? 6 : 4);
   ivec4 m = (code & ((1 << n) - 1)) >> 1;
   ivec4 b = lay == 1 ? (m << 7) | (m << 1) | (m >> 1)
                      : (lay == 2 ? (m << 4) | (m >> 4) : (m << 6) | m);
   ivec4 a = (code & 1) * 0x1ff;
   ivec4 t = ((code >> n) * (lay == 1 ? 26 : (lay == 2 ? 5 : 22)) + b) ^ a;
   return (a & 0x80) | (t >> 2);
}

struct ldr_fit {
   float err;
   int lay;
   uint part;           /* LDR_PART2 entry (layout 1) */
   uint a0, a1, b0, b1; /* endpoint codes of both partitions, 8 bits each */
   uvec2 w;             /* 4 bits per texel */
   uint aw;             /* layout 3: 2 bits per texel */
};

uint
ldr_pack(ivec4 v)
{
   return uint(v.x | (v.y << 8) | (v.z << 16) | (v.w << 24));
}

ldr_fit ldr_best;
uint ldr_side; /* texels above the mean on the axis of the last fit */

#define LDR_ROWS [[dont_unroll]] for (int r = 0; r < 4; r++)
#define LDR_R(t) vec4((t) & 0xffu)
#define LDR_G(t) vec4(((t) >> 8) & 0xffu)
#define LDR_B(t) vec4(((t) >> 16) & 0xffu)
#define LDR_A(t) vec4((t) >> 24)

void
ldr_try(int lay, uint part)
{
   const float ach = lay == 2 ? 1.0 : 0.0; /* fit alpha with the colour */
   const vec4 ch = vec4(1.0, 1.0, 1.0, ach);
   const float top = lay == 0 ? 11.0 : (lay == 2 ? 7.0 : 3.0);
   const float step = 64.0 / top;
   ldr_fit f;
   f.err = 0.0;
   f.lay = lay;
   f.part = part;
   f.w = uvec2(0u);
   f.aw = 0u;
   f.b0 = f.b1 = 0u;

   [[dont_unroll]] for (int s = 0; s < (lay == 1 ? 2 : 1); s++) {
      const uint mask = lay != 1 ? 0xffffu : (s == 1 ? part >> 16 : ~(part >> 16));

      /* Mean and covariance. */
      vec4 m = vec4(0.0), diag = vec4(0.0);
      vec3 rg_rb_gb = vec3(0.0), a_rgb = vec3(0.0);
      float n = 0.0;
      LDR_ROWS {
         const uvec4 t = ldr_tx[r];
         const vec4 on = vec4((uvec4(mask >> (4 * r)) >> uvec4(0, 1, 2, 3)) & 1u);
         const vec4 cr = LDR_R(t) * on, cg = LDR_G(t) * on, cb = LDR_B(t) * on;
         const vec4 ca = LDR_A(t) * on * ach;
         n += dot(on, vec4(1.0));
         m += vec4(dot(cr, on), dot(cg, on), dot(cb, on), dot(ca, on));
         diag += vec4(dot(cr, cr), dot(cg, cg), dot(cb, cb), dot(ca, ca));
         rg_rb_gb += vec3(dot(cr, cg), dot(cr, cb), dot(cg, cb));
         a_rgb += vec3(dot(ca, cr), dot(ca, cg), dot(ca, cb));
      }
      const vec4 mean = m / max(n, 1.0);
      diag -= m * mean;
      rg_rb_gb -= m.xxy * mean.yzz;
      a_rgb -= m.xyz * mean.w;

      vec4 ax = vec4(diag.x, rg_rb_gb.x, rg_rb_gb.y, a_rgb.x);
      float big = diag.x;
      if (diag.y > big) {
         ax = vec4(rg_rb_gb.x, diag.y, rg_rb_gb.z, a_rgb.y);
         big = diag.y;
      }
      if (diag.z > big) {
         ax = vec4(rg_rb_gb.yz, diag.z, a_rgb.z);
         big = diag.z;
      }
      if (diag.w > big) {
         ax = vec4(a_rgb, diag.w);
         big = diag.w;
      }
      if (big > 0.5) {
         [[dont_unroll]] for (int k = 0; k < 4; k++) {
            ax = diag * ax +
                 vec4(rg_rb_gb.x * ax.y + rg_rb_gb.y * ax.z + a_rgb.x * ax.w,
                      rg_rb_gb.x * ax.x + rg_rb_gb.z * ax.z + a_rgb.y * ax.w,
                      rg_rb_gb.y * ax.x + rg_rb_gb.z * ax.y + a_rgb.z * ax.w,
                      dot(a_rgb, ax.xyz));
            vec4 q = abs(ax);
            ax /= max(max(q.x, q.y), max(q.z, q.w));
         }
         ax /= sqrt(dot(ax, ax));
      } else {
         ax = vec4(0.0);
      }

      float lo = 0.0, hi = 0.0;
      uint side = 0u;
      const float am = dot(mean, ax);
      LDR_ROWS {
         const uvec4 t = ldr_tx[r];
         const uvec4 on = (uvec4(mask >> (4 * r)) >> uvec4(0, 1, 2, 3)) & 1u;
         const vec4 d = (LDR_R(t) * ax.x + LDR_G(t) * ax.y + LDR_B(t) * ax.z +
                         LDR_A(t) * ax.w - am) * vec4(on);
         lo = min(min(lo, min(d.x, d.y)), min(d.z, d.w));
         hi = max(max(hi, max(d.x, d.y)), max(d.z, d.w));
         const uvec4 up = uvec4(greaterThan(d, vec4(0.0))) << uvec4(0, 1, 2, 3);
         side |= (up.x | up.y | up.z | up.w) << (4 * r);
      }
      ldr_side = side;

      vec4 a = mean + ax * lo, b = mean + ax * hi;
      float best = 1e30;
      uvec2 best_w = uvec2(0u);
      uint best_e0 = 0u, best_e1 = 0u;
      [[dont_unroll]] for (int pass = 0; pass < 2; pass++) {
         ivec4 e0 = ivec4(clamp(a + 0.5, 0.0, 255.0));
         ivec4 e1 = ivec4(clamp(b + 0.5, 0.0, 255.0));
         if (lay != 0) {
            e0 = ivec4(ldr_code(lay, e0.x), ldr_code(lay, e0.y),
                       ldr_code(lay, e0.z), ldr_code(lay, e0.w));
            e1 = ivec4(ldr_code(lay, e1.x), ldr_code(lay, e1.y),
                       ldr_code(lay, e1.z), ldr_code(lay, e1.w));
         }
         ivec4 v0 = ldr_unquant(lay, e0), v1 = ldr_unquant(lay, e1);
         uint p0 = ldr_pack(e0), p1 = ldr_pack(e1);
         /* The second endpoint must have the larger RGB sum: the other order
          * selects the blue-contracted decode. */
         if (v1.x + v1.y + v1.z < v0.x + v0.y + v0.z) {
            ivec4 q = v0; v0 = v1; v1 = q;
            uint pq = p0; p0 = p1; p1 = pq;
         }
         const vec4 base = vec4(v0), axis = vec4(v1 - v0) * ch;
         const float len2 = dot(axis, axis);
         const float inv = len2 > 0.0 ? top / len2 : 0.0;
         float err = 0.0, ut = 0.0, tt = 0.0;
         vec4 st = vec4(0.0);
         uvec2 wk = uvec2(0u);
         LDR_ROWS {
            const uvec4 t = ldr_tx[r];
            const uvec4 onu = (uvec4(mask >> (4 * r)) >> uvec4(0, 1, 2, 3)) & 1u;
            const vec4 on = vec4(onu);
            const vec4 dr = (LDR_R(t) - base.x) * on, dg = (LDR_G(t) - base.y) * on;
            const vec4 db = (LDR_B(t) - base.z) * on;
            const vec4 da = (LDR_A(t) - base.w) * on * ach;
            const vec4 k = floor(clamp((dr * axis.x + dg * axis.y + db * axis.z +
                                        da * axis.w) * inv + 0.5, 0.0, top)) * on;
            vec4 w = floor(k * step + 0.5);
            const uvec4 ku = uvec4(k);
            /* QUANT_12 weights are not the evenly spaced ones. */
            if (lay == 0)
               w += vec4((uvec4(0x640u) >> ku) & 1u) - vec4((uvec4(0x26u) >> ku) & 1u);
            w *= 1.0 / 64.0;
            st += vec4(dot(dr, w), dot(dg, w), dot(db, w), dot(da, w));
            tt += dot(w, w);
            ut += dot(w, vec4(1.0));
            err += dot(dr, dr) + dot(dg, dg) + dot(db, db) + dot(da, da);
            const uint bits = ku.x | (ku.y << 4) | (ku.z << 8) | (ku.w << 12);
            if (r < 2)
               wk.x |= bits << (16 * r);
            else
               wk.y |= bits << (16 * r - 32);
         }
         /* |d - w axis|^2 summed. */
         err = max(err - 2.0 * dot(axis, st) + len2 * tt, 0.0);
         if (err < best) {
            best = err;
            best_w = wk;
            best_e0 = p0;
            best_e1 = p1;
         }
         /* Least squares over offsets from the first endpoint: with weights
          * t and u = 1 - t, sums over u follow from those over t. */
         const float uu = n - 2.0 * ut + tt;
         ut -= tt;
         const vec4 su = (m - base * n) * ch - st;
         const float det = uu * tt - ut * ut;
         if (det < 1e-3)
            break;
         a = base + (tt * su - ut * st) / det;
         b = base + (uu * st - ut * su) / det;
      }
      f.err += best;
      f.w |= best_w;
      if (s == 0) {
         f.a0 = best_e0;
         f.a1 = best_e1;
      } else {
         f.b0 = best_e0;
         f.b1 = best_e1;
      }
   }

   if (lay == 3) {
      /* Alpha: the range of the block, four levels. */
      float lo = 255.0, hi = 0.0;
      LDR_ROWS {
         const vec4 v = LDR_A(ldr_tx[r]);
         lo = min(min(lo, min(v.x, v.y)), min(v.z, v.w));
         hi = max(max(hi, max(v.x, v.y)), max(v.z, v.w));
      }
      int e0 = ldr_code(3, int(lo)), e1 = ldr_code(3, int(hi));
      ivec4 v = ldr_unquant(3, ivec4(e0, e1, 0, 0));
      f.a0 = bitfieldInsert(f.a0, uint(e0), 24, 8);
      f.a1 = bitfieldInsert(f.a1, uint(e1), 24, 8);
      const float base = float(v.x), axis = float(v.y - v.x);
      const float dir = axis != 0.0 ? 3.0 / axis : 0.0;
      LDR_ROWS {
         const vec4 d = LDR_A(ldr_tx[r]) - base;
         const vec4 k = floor(clamp(d * dir + 0.5, 0.0, 3.0));
         const vec4 e = d - axis * floor(k * step + 0.5) * (1.0 / 64.0);
         const uvec4 ku = uvec4(k) << uvec4(0, 2, 4, 6);
         f.err += dot(e, e);
         f.aw |= (ku.x | ku.y | ku.z | ku.w) << (8 * r);
      }
   }
   if (f.err < ldr_best.err)
      ldr_best = f;
}

/* Append n bits of v at pos, up from bit 0, or down from bit 127 with the bits
 * reversed. */
void
ldr_put(inout int pos, bool down, uint v, int n)
{
   int p = down ? 128 - pos - n : pos;
   uint u = down ? bitfieldReverse(v) >> (32 - n) : v;
   ldr_blk[p >> 5] |= u << (p & 31);
   if ((p & 31) + n > 32)
      ldr_blk[(p >> 5) + 1] |= u >> (32 - (p & 31));
   pos += n;
}

/* Integer sequence encoding of count values (8 bits each in seq) with n low
 * bits each, and trits or quints. */
void
ldr_ise(int pos, bool down, bool quint, int n, int count, uvec4 seq)
{
   const uint m = (1u << n) - 1u;
   const int per = quint ? 3 : 5;
   [[dont_unroll]] for (int i = 0; i < count; i += per) {
      uint idx = 0u, mul = 1u;
      [[dont_unroll]] for (int k = i; k < min(i + per, count); k++) {
         idx += (((seq[k >> 2] >> (8 * (k & 3))) & 0xffu) >> n) * mul;
         mul *= quint ? 5u : 3u;
      }
      uint t = uint(quint ? LDR_QUINTS[idx] : LDR_TRITS[idx]);
      [[dont_unroll]] for (int k = 0; k < min(per, count - i); k++) {
         /* Bits of t after value k: 3 2 2 (quints), 2 2 1 2 1 (trits). */
         int nt = quint ? (k == 0 ? 3 : 2) : (k == 2 || k == 4 ? 1 : 2);
         uint v = (seq[(i + k) >> 2] >> (8 * ((i + k) & 3))) & 0xffu;
         ldr_put(pos, down, (v & m) | ((t & ((1u << nt) - 1u)) << n), n + nt);
         t >>= nt;
      }
   }
}

/* Interleave the bytes of both ends: x0 x1 y0 y1, z0 z1 w0 w1. */
uvec2
ldr_pairs(uint e0, uint e1)
{
   uvec2 l = uvec2(e0 & 0xffffu, e0 >> 16), h = uvec2(e1 & 0xffffu, e1 >> 16);
   l = (l | (l << 8)) & 0xff00ffu;
   h = (h | (h << 8)) & 0xff00ffu;
   return l | (h << 8);
}

void
ldr_emit()
{
   const int lay = ldr_best.lay;
   const bool dual = lay == 3;
   int pos = 0;

   /* Block mode; layout 1: two partitions, seed, one endpoint mode (8) for
    * both; else the endpoint mode (8 RGB, 12 RGBA). */
   ldr_blk = uvec4(lay == 0   ? 0x251u | (8u << 13)
                   : lay == 1 ? 0x42u | (1u << 11) |
                                   ((ldr_best.part & 0x3ffu) << 13) | (8u << 25)
                   : lay == 2 ? 0x53u | (12u << 13)
                              : 0x442u | (12u << 13),
                   0u, 0u, 0u);

   /* Endpoints r0 r1 g0 g1 b0 b1 (a0 a1), partition after partition. */
   const uvec2 a = ldr_pairs(ldr_best.a0, ldr_best.a1);
   uvec4 seq = uvec4(a, 0u, 0u);
   if (lay == 1) {
      const uvec2 b = ldr_pairs(ldr_best.b0, ldr_best.b1);
      seq.y = (a.y & 0xffffu) | (b.x << 16);
      seq.z = (b.x >> 16) | (b.y << 16);
   }
   if (lay == 0) {
      ldr_blk.x |= seq.x << 17;
      ldr_blk.y = (seq.x >> 15) | ((seq.y & 0xffffu) << 17);
      ldr_blk.z = (seq.y & 0xffffu) >> 15;
   } else {
      ldr_ise(lay == 1 ? 29 : 17, false, lay == 1,
              lay == 1 ? 3 : (lay == 2 ? 6 : 4), lay == 1 ? 12 : 8, seq);
   }

   if (lay == 0) {
      /* ISE codes of the 12 levels, 4 bits each. */
      const uvec2 code = uvec2(0x7ba62840u, 0x1593u);
      seq = uvec4(0u);
      [[dont_unroll]] for (int i = 0; i < 16; i++) {
         uint k = (ldr_best.w[i >> 3] >> (4 * (i & 7))) & 15u;
         seq[i >> 2] |= ((code[k >> 3] >> (4u * (k & 7u))) & 15u) << (8 * (i & 3));
      }
      ldr_ise(0, true, false, 2, 16, seq);
      return;
   }
   [[dont_unroll]] for (int i = 0; i < 16; i++) {
      uint k = (ldr_best.w[i >> 3] >> (4 * (i & 7))) & 15u;
      if (dual)
         k |= ((ldr_best.aw >> (2 * i)) & 3u) << 2;
      ldr_put(pos, true, k, dual ? 4 : (lay == 2 ? 3 : 2));
   }
   /* Second plane = alpha: two bits, not reversed, below the weights. */
   if (dual)
      ldr_blk.y |= 3u << 30;
}

/* The table entry closest to the split of the texels at the mean of the last
 * fit (for the three-subset BC7 modes, which have no ASTC layout). */
uint
ldr_split()
{
   int bd = 99;
   uint best = 0u;
   [[dont_unroll]] for (int k = 0; k < 64; k++) {
      uint e = LDR_PART2[k];
      int d = bitCount((e >> 16) ^ ldr_side);
      d = min(d, 16 - d);
      if (d < bd) {
         bd = d;
         best = e;
      }
   }
   return best;
}

/* shape: BC7 two-subset partition (0..63), -1 for one subset, -2 for three. */
void
ldr_encode(int shape)
{
   /* BC7 mode 6 cannot always hold alpha 255 exactly: 254 is opaque too. */
   uint amin = 255u;
   LDR_ROWS {
      const uvec4 v = ldr_tx[r] >> 24;
      amin = min(min(amin, min(v.x, v.y)), min(v.z, v.w));
   }
   const bool alpha = amin < 254u;

   ldr_best.err = 1e30;
   /* One call site: every inlined copy costs compile time. */
   [[dont_unroll]] for (int k = 0; k < (alpha || shape != -1 ? 2 : 1); k++) {
      uint part = 0u;
      if (!alpha && k == 1)
         part = shape >= 0 ? LDR_PART2[shape] : ldr_split();
      ldr_try(alpha ? 2 + k : k, part);
   }
   ldr_emit();
}
