/*
 * Copyright 2026 PanVK-kbase contributors
 * SPDX-License-Identifier: MIT
 *
 * ASTC 4x4 HDR block encoder for the small form of BC6H UF16. Included by
 * panvk_bc_astc.comp (GLSL) and by the host tests (C): the code is in the
 * common GLSL/C subset (I()/U()/F() casts, V3() vectors, globals instead of
 * out parameters).
 *
 * Every region of a BC6H block is a line in colour space, and its indices
 * say where on the line a texel lies. So the start is no search: least
 * squares over the texels and their BC6H indices give the line of each
 * region in the LNS domain, in which the ASTC HDR decoder interpolates.
 *
 *   astc_begin(shape)               shape: BC6H partition, -1 for one region
 *   astc_texel(p, s, h, t)          p = 0 to 15 in order; s: BC6H region, h:
 *                                   fp16 bits (0..0x7bff), t: BC6H weight / 64
 *   astc_finish(two)                writes g_blk; two: allow two partitions
 *
 * Four forms, all with a 4x4 grid of weights and one plane:
 *
 *   form  partitions  endpoints      levels  weights
 *   0     1           mode 11 (RGB)  192     16
 *   1     2           mode 7 (scale) 80      8
 *   2     2           mode 11 (RGB)  40      4
 *   3     1           mode 11 (RGB)  256     8
 *
 * Form 3 takes the place of form 0 if the line is short (512 LNS units, a
 * quarter of a stop): finer ends count more there than finer weights. One
 * partition is enough if the BC6H block has one region or if its error is
 * below ASTC_GOOD. Otherwise the form with the smallest error wins. The
 * winner is fitted once more by least squares over its own weights, but not
 * form 1.
 */

/* Error that is good enough for one partition: the sum over the 48 values
 * of the block of the squared difference in LNS units (2048 per stop). This
 * is 0.045 stops RMS. It costs 0.01 dB and saves the second partition in
 * 61 % of the groups of 8x2 blocks of the test pictures. */
#ifndef ASTC_GOOD
#define ASTC_GOOD 4e5
#endif

/* For each BC6H partition: ASTC partition seed << 16 | texels of partition
 * 1. 27 shapes exist in ASTC, the others differ in one texel (16, 27, 28,
 * 30) or three (31). Found by a search over the 1024 seeds for the fewest
 * differing texels. */
CARR(uint, ASTC_SHAPE, 32)
   0x01cccccu, 0x0148888u, 0x0101111u, 0x01decc8u, 0x05b377fu, 0x009feecu,
   0x06b0137u, 0x048137fu, 0x095c800u, 0x0cc0013u, 0x032fe80u, 0x07217ffu,
   0x1f00017u, 0x01100ffu, 0x04efff0u, 0x0270fffu, 0x3e100efu, 0x0fcff71u,
   0x33c8effu, 0x02b08ceu, 0x09c008cu, 0x0747310u, 0x0d2ceffu, 0x1dc7331u,
   0x111088cu, 0x2acceefu, 0x1676666u, 0x09fcd93u, 0x031e813u, 0x0f6f00fu,
   0x125708eu, 0x0634666u
CEND

GLOBAL uint g_blk[4];   /* output block */

GLOBAL uint g_rg[16];   /* texels, 16-bit LNS values */
GLOBAL uint g_b[8];
GLOBAL uint g_mask;     /* texels of ASTC partition 1 */
GLOBAL uint g_seed;
GLOBAL bool g_flip;     /* BC6H region 0 is ASTC partition 1 */
GLOBAL bool g_one;      /* one BC6H region */

/* Sums for the least squares, [0]: all texels, [1]: partition 1.
 * m: count, sum of t, sum of t t. */
GLOBAL vec3 g_m[2], g_sl[2], g_stl[2];
GLOBAL vec2 g_lo, g_hi; /* range of t in each partition */

GLOBAL vec3 g_p[2], g_q[2];     /* ends of the lines */
GLOBAL vec3 g_e0[2], g_e1[2];   /* endpoints as the decoder sees them */
GLOBAL uint g_c0, g_c1, g_c2;   /* endpoint codes, 8 bits each */
GLOBAL uint g_w0, g_w1;         /* weights, 4 bits each */
GLOBAL uint g_code;

/* The host tests also look at the endpoints. */
#ifndef ASTC_DBG_SAVE
#define ASTC_DBG_SAVE
#define ASTC_DBG_LOAD
#define ASTC_DBG_FORM
#endif

/* fp16 bits h (an integer) -> 16-bit LNS value (5-bit exponent e, 11-bit
 * piecewise linear mantissa) at the centre of the interval that decodes to
 * h. With t = 8 (h - 1024 e) + 4 the mantissa is the least of t / 3,
 * (t + 512) / 4 and (t + 2048) / 5; here multiplied out. */
float
astc_lns(float h)
{
   float e = floor(h * 0.0009765625);
   return min(min(h * 2.6666667 + (1.3333333 - e * 682.66667), h + h + 129.0),
              h * 1.6 + (e * 409.6 + 410.4));
}

vec3
astc_get(int p)
{
   uint b = g_b[p >> 1];
   return V3(F(g_rg[p] & 0xffffu), F(g_rg[p] >> 16),
             F((p & 1) == 0 ? b & 0xffffu : b >> 16));
}

int
bit_of(int v, int b)
{
   return (v >> b) & 1;
}

void
astc_sums_clear()
{
   for (int k = 0; k < 2; k++) {
      g_m[k] = V3(0.0, 0.0, 0.0);
      g_sl[k] = g_m[k];
      g_stl[k] = g_m[k];
   }
}

/* Texel v at place t of the line of partition s (0.0 or 1.0). */
void
astc_sums_add(vec3 v, float t, float s)
{
   float ts = t * s;
   g_m[0] += V3(1.0, t, t * t);
   g_sl[0] += v;
   g_stl[0] += v * t;
   g_m[1] += V3(s, ts, t * ts);
   g_sl[1] += v * s;
   g_stl[1] += v * ts;
}

/* Line of a partition from its sums, ends at t = lo and hi. */
void
astc_line(int k, vec3 m, vec3 sl, vec3 stl, float lo, float hi)
{
   float det = m[0] * m[2] - m[1] * m[1];
   vec3 d = (stl * m[0] - sl * m[1]) * (det > 1e-3 ? 1.0 / det : 0.0);
   vec3 c = (sl - d * m[1]) * (1.0 / m[0]);
   g_p[k] = c + d * lo;
   g_q[k] = c + d * hi;
}

/* Quantize the endpoint value v (0..255) to the levels of the form without
 * a change of its top bits (6, 4 and 3), because they select the endpoint
 * layout. Returns the value the decoder gets. g_code: trit or quint, then
 * the low bits, then the sign bit, as the integer sequence encoding has
 * them. This is the unquantization of the ASTC specification in floats,
 * exact for all 256 values: with x = min(v, 255 - v), the sign bit is
 * v > x, the low bits are k = x / step, and trit or quint t adds t q. */
int
astc_quant(int form, int v)
{
   float step = form == 0 ? 4.0 : (form == 1 ? 16.0 : 32.0);
   float istep = form == 0 ? 0.25 : (form == 1 ? 0.0625 : 0.03125);
   float iq = form == 0 ? 1.0 : (form == 1 ? 0.3046875 : 0.1484375);
   float q = form == 0 ? 1.0 : (form == 1 ? 3.25 : 6.5);
   float kq = form == 0 ? 0.0 : (form == 1 ? 0.125 : 0.6);
   float tmax = form == 0 ? 2.0 : 4.0;
   float code = form == 0 ? 64.0 : (form == 1 ? 16.0 : 8.0);

   float f = F(v), x = min(f, 255.0 - f);
   float k = floor(x * istep);
   float t = floor(min((x - k * step) * iq + 0.5, tmax));
   float y = k * step + floor(t * q + k * kq);
   bool a = f > x;
   if (form == 3) {
      g_code = U(v);
      return v;
   }
   g_code = U(t * code + (k + k) + (a ? 1.0 : 0.0));
   return I(a ? 255.0 - y : y);
}

vec3
astc_clamp(vec3 v)
{
   return V3(clamp(v[0], 0.0, 65520.0), clamp(v[1], 0.0, 65520.0),
             clamp(v[2], 0.0, 65520.0));
}

int
rnd_div(float v, float k, float hi)
{
   return I(clamp(v * k + 0.5, 0.0, hi));
}

/* Encode the ends g_p[k], g_q[k] in endpoint mode 11 (HDR RGB, direct).
 * Returns its 6 codes in g_x0 (4) and g_x1 (2). The layout is the most exact
 * one whose fields can hold the values; every field is taken from the
 * quantized fields before it, so the errors do not add up. */
GLOBAL uint g_x0, g_x1;

void
astc_mode11(int form, int k)
{
   vec3 P = astc_clamp(g_p[k]) * 0.0625, Q = astc_clamp(g_q[k]) * 0.0625;
   float mp = max(max(P[0], P[1]), P[2]), mq = max(max(Q[0], Q[1]), Q[2]);
   if (mp > mq) {
      vec3 T = P;
      P = Q;
      Q = T;
      mq = mp;
   }
   int maj = Q[0] >= mq ? 0 : (Q[1] >= mq ? 1 : 2);
   float R0 = maj == 0 ? P[0] : (maj == 1 ? P[1] : P[2]);
   float G0 = maj == 1 ? P[0] : P[1], G1 = maj == 1 ? Q[0] : Q[1];
   float B0 = maj == 2 ? P[0] : P[2], B1 = maj == 2 ? Q[0] : Q[2];
   float b = max(mq - G1, mq - B1), c = mq - R0;
   float d = max(abs(G1 - G0 - c), abs(B1 - B0 - c));

   /* The layout (sub-mode) with the finest step that holds the values. 1, 6
    * and 7 are left out, they gain less than 0.02 dB. 8: direct layout. */
   int m = 8;
   if (b < 1024.0 && c < 512.0 && d < 512.0) m = 0;
   if (b < 2048.0 && c < 512.0 && d < 256.0 && m == 8) m = 1;
   if (b < 256.0 && c < 512.0 && d < 256.0) m = 2;
   if (b < 512.0 && c < 512.0 && d < 128.0) m = 3;
   if (form != 2 && b < 512.0 && c < 128.0 && d < 32.0) m = 4;
   if (b < 128.0 && c < 512.0 && d < 64.0) m = 5;

   vec3 A, D;
   uint c0, c1, c2, c3, c4, c5;
   if (m == 8) {
      /* 8, 8 and 7 bits. */
      A[0] = F(astc_quant(form, rnd_div(P[0], 0.0625, 255.0)) << 8); c0 = g_code;
      D[0] = F(astc_quant(form, rnd_div(Q[0], 0.0625, 255.0)) << 8); c1 = g_code;
      A[1] = F(astc_quant(form, rnd_div(P[1], 0.0625, 255.0)) << 8); c2 = g_code;
      D[1] = F(astc_quant(form, rnd_div(Q[1], 0.0625, 255.0)) << 8); c3 = g_code;
      A[2] = F(astc_quant(form, rnd_div(P[2], 0.03125, 127.0) + 128) << 9) - 65536.0; c4 = g_code;
      D[2] = F(astc_quant(form, rnd_div(Q[2], 0.03125, 127.0) + 128) << 9) - 65536.0; c5 = g_code;
   } else {
      /* All fields are multiples of s: a (bright end, main channel), b
       * (distance of the other channels), c (distance of the dark end), d
       * (its correction for the other channels). */
      bool m3 = m == 3, m4 = m == 4, m5 = m == 5, m25 = m == 2 || m5;
      bool m01 = m < 2, m14 = m == 1 || m4;
      float s = m01 ? 8.0 : (m >= 4 ? 2.0 : 4.0);
      float is = m01 ? 0.125 : (m >= 4 ? 0.5 : 0.25);
      float bm = m25 ? 63.0 : (m14 ? 255.0 : 127.0);
      float cm = m01 || m4 ? 63.0 : (m5 ? 255.0 : 127.0);
      float lim = m4 ? 16.0 : (m == 1 || m3 || m5 ? 32.0 : 64.0);

      int a = rnd_div(mq, is, m01 ? 511.0 : (m >= 4 ? 2047.0 : 1023.0));
      a = (a & ~255) + astc_quant(form, a & 255); c0 = g_code;
      float aa = F(a) * s;
      int cc = rnd_div(aa - R0, is, cm);
      cc = (cc & ~63) + (astc_quant(form, (cc & 63) + ((a >> 2) & 64) +
                                          ((m & 1) << 7)) & 63); c1 = g_code;
      int b0 = rnd_div(aa - G1, is, bm), b1 = rnd_div(aa - B1, is, bm);
      int x2 = m14 ? b0 >> 7 : (m3 ? (a >> 9) & 1 : cc >> 7);
      int x3 = m14 ? b1 >> 7 : (cc >> 6) & 1;
      b0 = (b0 & ~63) + (astc_quant(form, (b0 & 127) + (m25 ? (a >> 3) & 64 : 0) +
                                          ((m & 2) << 6)) & 63); c2 = g_code;
      b1 = (b1 & ~63) + (astc_quant(form, (b1 & 127) +
                                          (m5 ? (a >> 4) & 64 : (m == 2 ? cc & 64 : 0)) +
                                          ((m & 4) << 5)) & 63); c3 = g_code;

      float ac = aa - F(cc) * s, g1 = aa - F(b0) * s, bl1 = aa - F(b1) * s;
      int d0 = rnd_div(ac - F(b0) * s - G0 + lim * s, is, lim + lim - 1.0) - I(lim);
      int d1 = rnd_div(ac - F(b1) * s - B0 + lim * s, is, lim + lim - 1.0) - I(lim);
      /* Bits 5 and 6: of d, or other fields. */
      bool m02 = m == 0 || m == 2;
      int h0 = m02 ? d0 & 96 : (x2 << 6) + (m4 ? (a >> 4) & 32 : d0 & 32);
      int h1 = m02 ? d1 & 96 : (x3 << 6) + (m4 ? (a >> 5) & 32 : d1 & 32);
      d0 = (d0 & ~31) + (astc_quant(form, (d0 & 31) + h0 + ((maj & 1) << 7)) & 31); c4 = g_code;
      d1 = (d1 & ~31) + (astc_quant(form, (d1 & 31) + h1 + ((maj >> 1) << 7)) & 31); c5 = g_code;

      float g0 = g1 - F(cc + d0) * s, bl0 = bl1 - F(cc + d1) * s;
      A = (maj == 0 ? V3(ac, g0, bl0) : (maj == 1 ? V3(g0, ac, bl0) : V3(bl0, g0, ac))) * 16.0;
      D = (maj == 0 ? V3(aa, g1, bl1) : (maj == 1 ? V3(g1, aa, bl1) : V3(bl1, g1, aa))) * 16.0;
   }
   g_e0[k] = astc_clamp(A);
   g_e1[k] = astc_clamp(D);
   g_x0 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
   g_x1 = c4 | (c5 << 8);
}

/* The same in endpoint mode 7 (HDR RGB base and scale): the bright end and
 * one distance for all channels. Returns 4 codes in g_x0. */
void
astc_mode7(int form, int k)
{
   vec3 P = astc_clamp(g_p[k]) * 0.0625, Q = astc_clamp(g_q[k]) * 0.0625;
   float S = Q[0] - P[0];
   if (S < 0.0) {
      Q = P;
      S = -S;
   }
   float mq = max(max(Q[0], Q[1]), Q[2]);
   int maj = Q[0] >= mq ? 0 : (Q[1] >= mq ? 1 : 2);
   float R = mq, G = maj == 1 ? Q[0] : Q[1], B = maj == 2 ? Q[0] : Q[2];
   float b = max(R - G, R - B);

   /* Layouts 0, 1 and 4 are left out, they gain 0.05 dB. 5: no main channel. */
   int m = 5;
   if (b < 512.0 && S < 1024.0) m = 3;
   if (b < 128.0 && S < 1024.0) m = 2;
   bool m2 = m == 2, m5 = m == 5;
   if (m5) {
      maj = 0;
      R = Q[0];
      G = Q[1];
      B = Q[2];
   }
   float s = m2 ? 4.0 : (m5 ? 32.0 : 8.0), is = m2 ? 0.25 : (m5 ? 0.03125 : 0.125);
   float gm = m2 ? 31.0 : (m5 ? 127.0 : 63.0);
   int mv = m5 ? 15 : (maj << 2) + m;

   int r = rnd_div(R, is, m2 ? 1023.0 : (m5 ? 127.0 : 511.0));
   r = (r & ~63) + (astc_quant(form, (r & 63) + ((mv & 3) << 6)) & 63);
   uint c0 = g_code;
   float rr = F(r) * s;
   int g = rnd_div(m5 ? G : rr - G, is, gm);
   int bl = rnd_div(m5 ? B : rr - B, is, gm);
   int sc = rnd_div(S, is, m2 ? 255.0 : 127.0);

   int hg = m2 ? ((r >> 3) & 96) : (g & 32) + (m5 ? g & 64 : (r >> 2) & 64);
   int hb = m2 ? ((r >> 1) & 96) : (bl & 32) + (m5 ? bl & 64 : (r >> 1) & 64);
   int hs = (sc & 96) + (m2 ? sc & 128 : (r & 64) << 1);
   g = (g & ~31) + (astc_quant(form, (g & 31) + hg + ((mv & 4) << 5)) & 31);
   uint c1 = g_code;
   bl = (bl & ~31) + (astc_quant(form, (bl & 31) + hb + ((mv & 8) << 4)) & 31);
   uint c2 = g_code;
   sc = (sc & ~31) + (astc_quant(form, (sc & 31) + hs) & 31);
   uint c3 = g_code;

   float g1 = m5 ? F(g) * s : rr - F(g) * s;
   float bl1 = m5 ? F(bl) * s : rr - F(bl) * s;
   vec3 D = (maj == 0 ? V3(rr, g1, bl1) : (maj == 1 ? V3(g1, rr, bl1) : V3(bl1, g1, rr))) * 16.0;
   S = F(sc) * s * 16.0;
   g_e1[k] = astc_clamp(D);
   g_e0[k] = astc_clamp(D - V3(S, S, S));
   g_x0 = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

/* Weights for g_e0, g_e1 (g_w0, g_w1). Returns the squared error. */
float
astc_weights(int form)
{
   float n = form == 0 ? 15.0 : (form == 2 ? 3.0 : 7.0);
   float step = form == 0 ? 4.0 : (form == 2 ? 21.0 : 9.0);
   float quarter = form == 0 ? 0.25 : 0.0;
   vec3 d0 = g_e1[0] - g_e0[0], d1 = g_e1[1] - g_e0[1];
   float i0 = n / max(dot(d0, d0), 1.0), i1 = n / max(dot(d1, d1), 1.0);
   float err = 0.0;

   g_w0 = 0u;
   g_w1 = 0u;
   UNROLL for (int p = 0; p < 16; p++) {
      bool s = (form == 1 || form == 2) && ((g_mask >> p) & 1u) != 0u;
      vec3 d = s ? d1 : d0;
      vec3 v = astc_get(p);
      vec3 u = v - (s ? g_e0[1] : g_e0[0]);
      float i = floor(clamp(dot(u, d) * (s ? i1 : i0), 0.0, n) + 0.5);
      /* The weight of index i, 0 to 64. */
      float w = i * step + floor(i * quarter) + (i + i > n ? 1.0 : 0.0);
      w *= 0.015625;
      u = u - d * w;
      err += dot(u, u);
      if (p < 8)
         g_w0 |= U(i) << (4 * p);
      else
         g_w1 |= U(i) << (4 * p - 32);
   }
   return err;
}

void
astc_begin(int shape)
{
   g_one = shape < 0;
   uint sh = g_one ? 0u : ASTC_SHAPE[max(shape, 0)];
   g_mask = sh & 0xffffu;
   g_seed = sh >> 16;
   g_flip = (sh & 1u) != 0u;
   g_lo = V2(1.0, 1.0);
   g_hi = V2(0.0, 0.0);
   astc_sums_clear();
}

void
astc_texel(int p, float s, vec3 h, float t)
{
   vec3 v = V3(astc_lns(h[0]), astc_lns(h[1]), astc_lns(h[2]));
   g_rg[p] = U(v[0] + 0.5) | (U(v[1] + 0.5) << 16);
   if ((p & 1) == 0)
      g_b[p >> 1] = U(v[2] + 0.5);
   else
      g_b[p >> 1] |= U(v[2] + 0.5) << 16;

   s = g_flip ? 1.0 - s : s;
   g_lo = V2(min(g_lo[0], t + s), min(g_lo[1], t + (1.0 - s)));
   g_hi = V2(max(g_hi[0], t - s), max(g_hi[1], t - (1.0 - s)));
   astc_sums_add(v, t, s);
}

/* 5 trits in 8 bits and 3 quints in 7 bits, ASTC specification, "integer
 * sequence encoding", solved for the packed value. */
uint
astc_trits(uint a, uint b, uint c, uint d, uint e)
{
   uint C = c < 2u ? (c << 4) | (b << 2) | a
                   : (b == 2u ? 12u | a : (b << 4) | (a << 2) | 3u);
   if (e < 2u)
      return (e << 7) | (d << 5) | C;
   return d < 2u ? (d << 7) | 0x60u | C : ((C >> 2) << 5) | 0x1cu | (C & 3u);
}

uint
astc_quints(uint a, uint b, uint c)
{
   if (a == 4u && b == 4u)
      return c == 4u ? 7u : (c << 3) | 6u;
   uint C = b == 4u ? (a << 3) | 5u : (b << 3) | a;
   return c < 4u ? (c << 5) | C
                 : (C & 0x18u) | ((~C & 6u) << 4) | 6u | (C & 1u);
}

/* Three codes of n low bits and a quint: 3 n + 7 bits. */
uint
astc_quint_group(uint c, int n)
{
   uint a = c & 0xffu, b = (c >> 8) & 0xffu, d = (c >> 16) & 0xffu;
   uint m = (1u << n) - 1u;
   uint q = astc_quints(a >> n, b >> n, d >> n);
   return (a & m) | ((q & 7u) << n) | ((b & m) << (n + 3)) |
          (((q >> 3) & 3u) << (2 * n + 3)) | ((d & m) << (2 * n + 5)) |
          ((q >> 5) << (3 * n + 5));
}

/* 8 weights of 4 bits, each below 8, to 8 weights of 3 bits. */
uint
astc_pack3(uint x)
{
   x = (x & 0x07070707u) | ((x >> 1) & 0x38383838u);
   return (x & 0x3fu) | ((x >> 2) & 0xfc0u) | ((x >> 4) & 0x3f000u) |
          ((x >> 6) & 0xfc0000u);
}

/* Assemble the block from g_c0..2 and g_w0..1. */
void
astc_emit(int form)
{
   uint e0, e1, w2, w3; /* endpoint bits; weight bits, bit 127 first */
   if (form == 0) {
      uint a = g_c0 & 0xffu, b = (g_c0 >> 8) & 0xffu, c = (g_c0 >> 16) & 0xffu,
           d = g_c0 >> 24, e = g_c1 & 0xffu, f = g_c1 >> 8;
      uint T = astc_trits(a >> 6, b >> 6, c >> 6, d >> 6, e >> 6);
      e0 = (a & 63u) | ((T & 3u) << 6) | ((b & 63u) << 8) |
           (((T >> 2) & 3u) << 14) | ((c & 63u) << 16) |
           (((T >> 4) & 1u) << 22) | ((d & 63u) << 23) |
           (((T >> 5) & 3u) << 29) | (e << 31);
      e1 = ((e & 63u) >> 1) | ((T >> 7) << 5) | ((f & 63u) << 6) | ((f >> 6) << 12);
      w3 = g_w0;
      w2 = g_w1;
      /* Block mode 0x242: 4x4 grid, 16 weights. Mode 11 at bit 13. */
      g_blk[0] = 0x242u | (11u << 13) | (e0 << 17);
      g_blk[1] = (e0 >> 15) | (e1 << 17);
      g_blk[2] = e1 >> 15;
   } else if (form == 3) {
      w3 = astc_pack3(g_w0) | (astc_pack3(g_w1) << 24);
      w2 = astc_pack3(g_w1) >> 8;
      /* Block mode 0x053: 4x4 grid, 8 weights. Mode 11 at bit 13. The 63 bits
       * that are left give the 6 endpoint values 8 bits each. */
      g_blk[0] = 0x053u | (11u << 13) | (g_c0 << 17);
      g_blk[1] = (g_c0 >> 15) | (g_c1 << 17);
      g_blk[2] = g_c1 >> 15;
   } else {
      uint hdr;
      if (form == 1) {
         uint a = astc_quint_group(g_c0, 4);                         /* 19 */
         uint b = astc_quint_group((g_c0 >> 24) | (g_c1 << 8), 4);   /* 19 */
         uint c = astc_quint_group(g_c1 >> 16, 4);                   /* 13 */
         e0 = a | (b << 19);
         e1 = (b >> 13) | (c << 6);
         hdr = 0x053u | (7u << 25);
         w3 = astc_pack3(g_w0) | (astc_pack3(g_w1) << 24);
         w2 = astc_pack3(g_w1) >> 8;
      } else {
         uint a = astc_quint_group(g_c0, 3);                         /* 16 */
         uint b = astc_quint_group((g_c0 >> 24) | (g_c1 << 8), 3);
         uint c = astc_quint_group((g_c1 >> 16) | (g_c2 << 16), 3);
         uint d = astc_quint_group(g_c2 >> 8, 3);
         e0 = a | (b << 16);
         e1 = c | (d << 16);
         hdr = 0x042u | (11u << 25);
         /* 2 bits per weight */
         uint x = g_w0, y = g_w1;
         x = (x | (x >> 2)) & 0x0f0f0f0fu;
         x = (x | (x >> 4)) & 0x00ff00ffu;
         y = (y | (y >> 2)) & 0x0f0f0f0fu;
         y = (y | (y >> 4)) & 0x00ff00ffu;
         w3 = (x & 0xffffu) | (x >> 8) | ((y | (y >> 8)) << 16);
         w2 = 0u;
      }
      /* Two partitions, seed at bit 13, one endpoint mode for both. */
      g_blk[0] = hdr | (1u << 11) | (g_seed << 13) | (e0 << 29);
      g_blk[1] = (e0 >> 3) | (e1 << 29);
      g_blk[2] = e1 >> 3;
   }
   g_blk[2] |= bitfieldReverse(w2);
   g_blk[3] = bitfieldReverse(w3);
}

void
astc_finish(bool two)
{
   /* Lines of the regions, from the BC6H indices. */
   vec3 m0 = g_m[0] - g_m[1], sl0 = g_sl[0] - g_sl[1], stl0 = g_stl[0] - g_stl[1];
   vec3 p0, q0, p1, q1;
   astc_line(0, m0, sl0, stl0, g_lo[0], g_hi[0]);
   p0 = g_p[0]; q0 = g_q[0];
   p1 = p0; q1 = q0;
   uint mask = g_mask;

   if (!g_one) {
      astc_line(1, g_m[1], g_sl[1], g_stl[1], g_lo[1], g_hi[1]);
      p1 = g_p[1]; q1 = g_q[1];

      /* One line for both: principal axis of the four ends, each with the
       * weight of its region. */
      vec3 c = (p0 + q0) * (m0[0] * 0.03125) + (p1 + q1) * (g_m[1][0] * 0.03125);
      float s0 = m0[0], s1 = g_m[1][0];
      vec3 a0 = p0 - c, a1 = q0 - c, a2 = p1 - c, a3 = q1 - c;
      vec3 d = a3 - a0;
      vec3 d2 = a1 - a2;
      if (dot(d2, d2) > dot(d, d)) d = d2;
      UNROLL for (int i = 0; i < 3; i++) {
         vec3 e = a0 * (dot(a0, d) * s0) + a1 * (dot(a1, d) * s0) +
                  a2 * (dot(a2, d) * s1) + a3 * (dot(a3, d) * s1);
         float k = max(max(abs(e[0]), abs(e[1])), abs(e[2]));
         if (k > 0.0)
            d = e * (1.0 / k);
      }
      float dd = 1.0 / max(dot(d, d), 1e-6);
      float t0 = dot(a0, d), t1 = dot(a1, d), t2 = dot(a2, d), t3 = dot(a3, d);
      g_p[0] = c + d * (min(min(t0, t1), min(t2, t3)) * dd);
      g_q[0] = c + d * (max(max(t0, t1), max(t2, t3)) * dd);
   }

   vec3 dr = g_q[0] - g_p[0];
   float range = max(max(abs(dr[0]), abs(dr[1])), abs(dr[2]));
   int form = range < 512.0 ? 3 : 0;
   g_mask = 0u;
   astc_mode11(form, 0);
   g_c0 = g_x0;
   g_c1 = g_x1;
   g_c2 = 0u;
   float err = astc_weights(form);

   if (two && !g_one && err > ASTC_GOOD) {
      uint c0 = g_c0, c1 = g_c1, c2 = 0u, w0 = g_w0, w1 = g_w1;
      ASTC_DBG_SAVE
      g_mask = mask;

      /* Scale only: the same centres, the mean distance. */
      vec3 c = (p0 + q0) * 0.5, d = q0 - p0;
      float a = (d[0] + d[1] + d[2]) * 0.16666667;
      g_p[0] = c - V3(a, a, a);
      g_q[0] = c + V3(a, a, a);
      c = (p1 + q1) * 0.5;
      d = q1 - p1;
      a = (d[0] + d[1] + d[2]) * 0.16666667;
      g_p[1] = c - V3(a, a, a);
      g_q[1] = c + V3(a, a, a);
      astc_mode7(1, 0);
      g_c0 = g_x0;
      astc_mode7(1, 1);
      g_c1 = g_x0;
      float e = astc_weights(1);
      if (e < err) {
         err = e;
         form = 1;
         c0 = g_c0; c1 = g_c1; w0 = g_w0; w1 = g_w1;
         ASTC_DBG_SAVE
      }

      /* With 4 weights the best ends lie a little inside the range. */
      d = (q0 - p0) * 0.05;
      g_p[0] = p0 + d;
      g_q[0] = q0 - d;
      d = (q1 - p1) * 0.05;
      g_p[1] = p1 + d;
      g_q[1] = q1 - d;
      astc_mode11(2, 0);
      g_c0 = g_x0;
      g_c1 = g_x1;
      astc_mode11(2, 1);
      g_c1 |= g_x0 << 16;
      g_c2 = (g_x0 >> 16) | (g_x1 << 16);
      e = astc_weights(2);
      if (e < err) {
         err = e;
         form = 2;
         ASTC_DBG_SAVE
      } else {
         g_c0 = c0; g_c1 = c1; g_c2 = c2; g_w0 = w0; g_w1 = w1;
         ASTC_DBG_LOAD
      }
      if (form == 0 || form == 3)
         g_mask = 0u;
   }

   /* Least squares over the chosen weights, kept if it helps. Form 1 would
    * gain 0.04 dB. */
   if (form != 1) {
      uint c0 = g_c0, c1 = g_c1, c2 = g_c2, w0 = g_w0, w1 = g_w1;
      ASTC_DBG_SAVE
      astc_sums_clear();
      UNROLL for (int p = 0; p < 16; p++) {
         float i = F(((p < 8 ? w0 : w1) >> (4 * (p & 7))) & 15u);
         astc_sums_add(astc_get(p), form == 0 ? i * 0.06666667 : (form == 3 ? i * 0.14285714 : i * 0.33333334),
                       F((g_mask >> p) & 1u));
      }
      astc_line(0, g_m[0] - g_m[1], g_sl[0] - g_sl[1], g_stl[0] - g_stl[1],
                0.0, 1.0);
      astc_mode11(form, 0);
      g_c0 = g_x0;
      g_c1 = g_x1;
      if (form == 2) {
         astc_line(1, g_m[1], g_sl[1], g_stl[1], 0.0, 1.0);
         astc_mode11(2, 1);
         g_c1 |= g_x0 << 16;
         g_c2 = (g_x0 >> 16) | (g_x1 << 16);
      }
      if (astc_weights(form) >= err) {
         g_c0 = c0; g_c1 = c1; g_c2 = c2; g_w0 = w0; g_w1 = w1;
         ASTC_DBG_LOAD
      }
   }
   astc_emit(form);
   ASTC_DBG_FORM
}
