#include "common.hlsli"

// Tiled matrix product for the prompt path: dst[row, col] = sum_k src0[row, k] * src1[col, k].
//
// The matrix-vector kernel re-reads src0 once per group of 4 columns, which is the right shape for
// single token decoding and the wrong one for a long prompt. Here a workgroup owns a TILE_M x TILE_N
// tile of dst and walks k in steps of TILE_K: each step dequantizes TILE_M x TILE_K weights into
// groupshared once and every one of them is then used TILE_N times from there. Accumulators live in
// registers, so there is no reduction tree and no groupshared traffic per output.
//
// TILE_K is 32: one Q4_0/Q8_0 block, and one sub-block of a K-quant super-block, so a tile never
// straddles a scale boundary.
//
// The dequantization mirrors dequant_row.hlsli, which the matrix-vector kernel uses and which the op
// suite covers; only the loop shape differs (a contiguous run of 32 instead of a lane-strided walk).
//
// defines: SRC0_<TYPE>, SRC1_F16 (f16 columns instead of f32). F32, F16, Q4_0, Q8_0, Q4_K and Q6_K have
// their own loader below; every other type with 32-value blocks uses dot_row from dequant_row.hlsli.
// MMID: mul_mat_id. Each workgroup takes one tile of the table that mul_mat_id_prep.hlsl makes: one
// expert and up to TILE_N of its (token, slot) pairs as the columns.
// src0 offsets/strides are in elements for float types and in blocks for quant types.

#if defined(BIG_TILE)
// exp1253 (port of the D3D12 fp32 big tile: exp504 / exp526 / exp832 / exp1177): 128 x 64 tile of dst per workgroup, 8 x 4 values per
// thread, Q4_0 / Q8_0 / Q4_K / Q5_K (exp1257) / Q6_K / F16 weights, k a multiple of 32, no MMID. The D3D12 integer-dot variant needs SM 6.4 and is not
// ported. Host switch GGML_D3D11_BIGTILE.
#ifndef BT_AMODE
#define BT_AMODE 0
#endif
#ifndef BT_BVEC
#define BT_BVEC 0
#endif
#ifndef BT_HALF
#define BT_HALF 0
#endif
// exp526: BT_AMODE 2 = one thread loads the whole 18-byte Q4_0 block as 5 aligned words (needs BT_ASPLIT=1); BT_BVEC 1 = float4 loads of the f32 columns
// exp504: bigger register tile for the dense prompt path (Q4_0 / Q8_0, f32 or f16 columns, no MMID).
// 128 x 64 tile of dst per workgroup, k in steps of 32, 256 threads; each thread owns 8 rows x 4 columns
// (32 accumulators, 12 groupshared reads per 32 FMA instead of 6 per 8). All 256 threads dequantize
// (two threads per src0 row, one 16-element half of the 32-element block each), the old kernel used 64.
// Rows of a thread are interleaved (ty + 16 * i) so a wave reads 16 consecutive groupshared words and
// writes 16 consecutive dst rows.
// BT_TM x BT_TN tile, BT_RM x BT_RN values per thread, (BT_TM / BT_RM) * (BT_TN / BT_RN) = 256 threads
#define TILE_M BT_TM
#define TILE_N BT_TN
#define TILE_K 32
#define NTHREADS 256
#define REG_M BT_RM
#define REG_N BT_RN
#define TH_Y (TILE_M / REG_M)
#define TH_X (TILE_N / REG_N)
#if defined(BT_ASPLIT)
#define A_SPLIT BT_ASPLIT               // threads per src0 row in the staging (threads beyond TILE_M * A_SPLIT stay idle there)
#else
#define A_SPLIT (NTHREADS / TILE_M)     // threads per src0 row in the staging
#endif
#define A_ELEMS (32 / A_SPLIT)          // block elements per staging thread
#define B_PARTS (NTHREADS / TILE_N)     // threads per src1 column in the staging
#define B_ELEMS (32 / B_PARTS)

#define src1  UAV_SLOT(0)
#define src0  UAV_SLOT(1)
#define dst   UAV_SLOT(2)

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint m;
    uint n;
    uint k;
    uint stride_01;
    uint stride_02;
    uint stride_03;
    uint stride_11;
    uint stride_12;
    uint stride_13;
    uint ne2;
    uint broadcast2;
    uint broadcast3;
    uint n_batches;
#if defined(DST_S1)
    uint dst_ld;      // dst column stride in elements (segmented weight part, exp1032)
#endif
    uint nwg_x;
};

#if BT_HALF && BT_BVEC && BT_LAYOUT == 1 && !defined(SRC1_F16) && (A_ELEMS == 32 || A_ELEMS == 16 || A_ELEMS == 8)
#define HALF_ON 1
groupshared uint Atile[TILE_K / 2][TILE_M];
groupshared uint Btile[TILE_K / 2][TILE_N];
#else
#define HALF_ON 0
groupshared float Atile[TILE_K][TILE_M];
groupshared float Btile[TILE_K][TILE_N];
#endif

[numthreads(NTHREADS, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
#if BT_LAYOUT == 1
    // each thread owns consecutive rows and columns (the layout of the 64 x 32 kernel)
    const uint tx        = tid % TH_X;
    const uint ty        = tid / TH_X;
#define BT_ROW(i) (ty * REG_M + (i))
#define BT_COL(j) (tx * REG_N + (j))
#else
    const uint ty        = tid % TH_Y;   // row group: rows ty + TH_Y * i
    const uint tx        = tid / TH_Y;   // column group: columns tx + TH_X * j
#define BT_ROW(i) (ty + TH_Y * (i))
#define BT_COL(j) (tx + TH_X * (j))
#endif
    const uint wg_linear = gid.y * nwg_x + gid.x;

    const uint tiles_m = (m + TILE_M - 1) / TILE_M;
    const uint tiles_n = (n + TILE_N - 1) / TILE_N;
    const uint tile_id = wg_linear % (tiles_m * tiles_n);
    const uint batch   = wg_linear / (tiles_m * tiles_n);
    if (batch >= n_batches) {
        return;
    }
    const uint dst2_idx  = batch % ne2;
    const uint dst3_idx  = batch / ne2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

    const uint row0 = (tile_id % tiles_m) * TILE_M;
    const uint col0 = (tile_id / tiles_m) * TILE_N;

    const uint a_batch = offset_src0 + src03_idx * stride_03 + src02_idx * stride_02;
    const uint b_batch = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12;

    // staging roles
    const uint a_row  = tid % TILE_M;
    const uint a_part = tid / TILE_M;          // elements a_part * A_ELEMS .. + A_ELEMS - 1 of the block
    const uint a_r    = row0 + a_row;
    const uint b_col  = tid / B_PARTS;         // the B_PARTS threads of one column are neighbours: contiguous src1 reads
    const uint b_part = tid % B_PARTS;         // k range b_part * B_ELEMS .. + B_ELEMS - 1
    const bool b_ok   = col0 + b_col < n;
    const uint b_base = b_batch + (col0 + b_col) * stride_11;

    float acc[REG_M][REG_N];
    [unroll] for (uint im = 0; im < REG_M; im++) {
        [unroll] for (uint jn = 0; jn < REG_N; jn++) {
            acc[im][jn] = 0.0f;
        }
    }

#if defined(SRC0_Q5_K)
    // exp1459: as exp1458 for Q5_K; the 32 qh bytes serve all 8 sub-blocks of a super-block, so they load once per 256 weights too
    uint  q5k_blk = 0xFFFFFFFFu;
    float q5k_d = 0.0f, q5k_dmin = 0.0f;
    uint  q5k_sc0 = 0u, q5k_sc1 = 0u, q5k_sc2 = 0u;
    uint  q5k_q[A_ELEMS / 4], q5k_h[A_ELEMS / 4];
    [unroll] for (uint q5k_j = 0; q5k_j < A_ELEMS / 4; q5k_j++) {
        q5k_q[q5k_j] = 0u;
        q5k_h[q5k_j] = 0u;
    }
#endif
#if defined(SRC0_Q6_K)
    // exp1459: Q6_K: d once per super-block; qh once per half (4 sub-blocks share it, 2 bits each); the ql words of
    // sub-blocks t = 0 and 1 of a half are kept for t = 2 and 3 (their high nibbles)
    uint  q6k_blk = 0xFFFFFFFFu;
    float q6k_d = 0.0f;
    uint  q6k_l0[A_ELEMS / 4], q6k_l1[A_ELEMS / 4], q6k_h[A_ELEMS / 4];
    [unroll] for (uint q6k_j = 0; q6k_j < A_ELEMS / 4; q6k_j++) {
        q6k_l0[q6k_j] = 0u;
        q6k_l1[q6k_j] = 0u;
        q6k_h[q6k_j]  = 0u;
    }
#endif
#if defined(SRC0_Q4_K)
    // exp1458 (idea from ds4 QWEN38_Q4_REGISTER_REUSE): the super-block header is loaded once per 256 weights (every 8th k step),
    // and the nibble words of an even sub-block are kept for the odd one (same bytes, high nibbles). Same arithmetic, same bits.
    uint  q4k_blk = 0xFFFFFFFFu;
    float q4k_d = 0.0f, q4k_dmin = 0.0f;
    uint  q4k_sc0 = 0u, q4k_sc1 = 0u, q4k_sc2 = 0u;
    uint  q4k_q[A_ELEMS / 4];
    [unroll] for (uint q4k_j = 0; q4k_j < A_ELEMS / 4; q4k_j++) {
        q4k_q[q4k_j] = 0u;
    }
#endif
    for (uint kt = 0; kt < k; kt += TILE_K) {
        if (a_part < A_SPLIT) {
        float vals[A_ELEMS];
        if (a_r < m) {
#if defined(SRC0_Q4_0)
            // block: f16 d, 16 bytes of nibbles; low nibbles are elements 0..15, high nibbles 16..31
            const uint base = (a_batch + a_r * stride_01 + kt / 32) * 18;
#if BT_AMODE >= 2 && A_ELEMS == 32
            uint w[5];
            const uint a0 = base & ~3u;
            [unroll] for (uint z = 0; z < 5; z++) {
                w[z] = src0.Load(a0 + 4 * z);
            }
            if ((base & 2u) != 0u) {
                [unroll] for (uint z2 = 0; z2 < 4; z2++) {
                    w[z2] = (w[z2] >> 16) | (w[z2 + 1] << 16);
                }
                w[4] = w[4] >> 16;
            }
            const float d = f16tof32(w[0] & 0xFFFFu);
            [unroll] for (uint j = 0; j < 4; j++) {
                const uint q = (w[j] >> 16) | (w[j + 1] << 16);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                    vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
                }
            }
#else
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            const float d = f16tof32(dbits);
#if A_ELEMS == 32
            [unroll] for (uint j = 0; j < 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                    vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
                }
            }
#else
            const uint e0     = a_part * A_ELEMS;       // first element of this thread
            const bool high   = e0 >= 16;
            const uint byte0  = e0 % 16;
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + byte0 + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint byte = byte_of(q, b);
                    vals[j * 4 + b] = ((float) (high ? (byte >> 4) : (byte & 0xFu)) - 8.0f) * d;
                }
            }
#endif
#endif
#elif defined(SRC0_Q4_K)
            // exp832: elements e0 .. e0 + A_ELEMS - 1 of sub-block s (layout: load_a_row of the 64 x 32 kernel below)
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint base = (a_batch + a_r * stride_01 + blk) * 144;
            if (blk != q4k_blk) {   // uniform: every thread is at the same kt
                uint w;
                LOAD_U32_UNALIGNED(src0, base, w);
                q4k_d    = f16tof32(w & 0xFFFFu);
                q4k_dmin = f16tof32(w >> 16);
                LOAD_U32_UNALIGNED(src0, base + 4, q4k_sc0);
                LOAD_U32_UNALIGNED(src0, base + 8, q4k_sc1);
                LOAD_U32_UNALIGNED(src0, base + 12, q4k_sc2);
                q4k_blk = blk;
            }
            const float d    = q4k_d;
            const float dmin = q4k_dmin;
            const uint sc0 = q4k_sc0, sc1 = q4k_sc1, sc2 = q4k_sc2;
            uint sc, mn;
            if (s < 4) {
                sc = byte_of(sc0, s) & 63u;
                mn = byte_of(sc1, s) & 63u;
            } else {
                sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
                mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
            }
            const float dl    = d * (float) sc;
            const float ml    = dmin * (float) mn;
            const uint  shift = (s & 1u) * 4u;
            const uint  qbase = base + 16 + 32 * (s / 2) + a_part * A_ELEMS;
            if ((s & 1u) == 0u) {   // even sub-block: load the words; the odd one reuses them
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q4k_q[j]);
                }
            }
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const uint q = q4k_q[j];
                [unroll] for (uint b = 0; b < 4; b++) {
                    vals[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
                }
            }
#elif defined(SRC0_Q5_K)
            // exp1257: Q5_K super-block of 176 bytes: f16 d, f16 dmin, 12 scale bytes (as Q4_K), 32 qh bytes, 128 qs bytes.
            // Sub-block s: low 4 bits from qs[32 * (s / 2) + l] (low nibble for even s, high for odd), bit 4 = bit s of qh[l]
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint base = (a_batch + a_r * stride_01 + blk) * 176;
            const uint  e0    = a_part * A_ELEMS;
            if (blk != q5k_blk) {   // uniform: every thread is at the same kt
                uint w;
                LOAD_U32_UNALIGNED(src0, base, w);
                q5k_d    = f16tof32(w & 0xFFFFu);
                q5k_dmin = f16tof32(w >> 16);
                LOAD_U32_UNALIGNED(src0, base + 4, q5k_sc0);
                LOAD_U32_UNALIGNED(src0, base + 8, q5k_sc1);
                LOAD_U32_UNALIGNED(src0, base + 12, q5k_sc2);
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, base + 16 + e0 + 4 * j, q5k_h[j]);
                }
                q5k_blk = blk;
            }
            const float d    = q5k_d;
            const float dmin = q5k_dmin;
            const uint sc0 = q5k_sc0, sc1 = q5k_sc1, sc2 = q5k_sc2;
            uint sc, mn;
            if (s < 4) {
                sc = byte_of(sc0, s) & 63u;
                mn = byte_of(sc1, s) & 63u;
            } else {
                sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
                mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
            }
            const float dl    = d * (float) sc;
            const float ml    = dmin * (float) mn;
            const uint  shift = (s & 1u) * 4u;
            const uint  qbase = base + 48 + 32 * (s / 2) + e0;
            if ((s & 1u) == 0u) {   // even sub-block: load the words; the odd one reuses them
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q5k_q[j]);
                }
            }
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const uint q = q5k_q[j], qh = q5k_h[j];
                [unroll] for (uint b = 0; b < 4; b++) {
                    const uint v = ((byte_of(q, b) >> shift) & 0xFu) | (((byte_of(qh, b) >> s) & 1u) << 4);
                    vals[j * 4 + b] = dl * (float) v - ml;
                }
            }
#elif defined(SRC0_Q6_K)
            // exp832: elements e0 .. e0 + A_ELEMS - 1 of sub-block s; scale d0 for elements 0..15, d1 for 16..31
            const uint blk  = kt / 256;
            const uint s    = (kt % 256) / 32;
            const uint h    = s / 4;
            const uint t    = s % 4;
            const uint e0   = a_part * A_ELEMS;
            const uint base = (a_batch + a_r * stride_01 + blk) * 210;
            if (blk != q6k_blk) {   // uniform: every thread is at the same kt
                uint dbits;
                LOAD_U16_UNALIGNED(src0, base + 208, dbits);
                q6k_d   = f16tof32(dbits);
                q6k_blk = blk;
            }
            const float d = q6k_d;
            const uint  ql_base = base + 64 * h + 32 * (t & 1u) + e0;
            const uint  qh_base = base + 128 + 32 * h + e0;
            const uint  lshift  = (t >> 1) * 4u;
            const uint  hshift  = t * 2u;
            uint scw;
            LOAD_U32_UNALIGNED(src0, base + 192 + 8 * h + 2 * t, scw);
            const float d0 = d * (float) sbyte_of(scw, 0);
            const float d1 = d * (float) sbyte_of(scw, 1);
            if (t == 0u) {   // first sub-block of a half: its qh bytes serve all 4
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, q6k_h[j]);
                }
            }
            if (t == 0u) {
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, q6k_l0[j]);
                }
            } else if (t == 1u) {
                [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                    LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, q6k_l1[j]);
                }
            }
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                const uint ql = (t & 1u) ? q6k_l1[j] : q6k_l0[j];
                const uint qh = q6k_h[j];
                const float dsc = (e0 + 4 * j < 16) ? d0 : d1;
                [unroll] for (uint b = 0; b < 4; b++) {
                    const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
                    vals[j * 4 + b] = dsc * (float) q;
                }
            }
#elif defined(SRC0_F16)
            // exp1177: F16 weights in the big tile (host: k % 32 == 0, no DP4a); F16_AL = every row starts 4-byte aligned
            const uint hb = (a_batch + a_r * stride_01 + kt + a_part * A_ELEMS) * 2;
#if defined(F16_AL) && (A_ELEMS == 32 || A_ELEMS == 16 || A_ELEMS == 8)   // FXC: no % in #if (exp1448)
            [unroll] for (uint j = 0; j < A_ELEMS / 8; j++) {
                const uint4 w = src0.Load4(hb + 16 * j);
                vals[j * 8 + 0] = f16tof32(w.x & 0xFFFFu); vals[j * 8 + 1] = f16tof32(w.x >> 16);
                vals[j * 8 + 2] = f16tof32(w.y & 0xFFFFu); vals[j * 8 + 3] = f16tof32(w.y >> 16);
                vals[j * 8 + 4] = f16tof32(w.z & 0xFFFFu); vals[j * 8 + 5] = f16tof32(w.z >> 16);
                vals[j * 8 + 6] = f16tof32(w.w & 0xFFFFu); vals[j * 8 + 7] = f16tof32(w.w >> 16);
            }
#else
            [unroll] for (uint j = 0; j < A_ELEMS / 2; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, hb + 4 * j, q);
                vals[2 * j]     = f16tof32(q & 0xFFFFu);
                vals[2 * j + 1] = f16tof32(q >> 16);
            }
#endif
#else
            // Q8_0 block: f16 d, 32 int8
            const uint base = (a_batch + a_r * stride_01 + kt / 32) * 34;
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base, dbits);
            const float d = f16tof32(dbits);
            [unroll] for (uint j = 0; j < A_ELEMS / 4; j++) {
                uint q;
                LOAD_U32_UNALIGNED(src0, base + 2 + a_part * A_ELEMS + 4 * j, q);
                [unroll] for (uint b = 0; b < 4; b++) {
                    vals[j * 4 + b] = (float) sbyte_of(q, b) * d;
                }
            }
#endif
        } else {
            [unroll] for (uint z = 0; z < A_ELEMS; z++) {
                vals[z] = 0.0f;
            }
        }
#if HALF_ON
        [unroll] for (uint kp = 0; kp < A_ELEMS / 2; kp++) {
            Atile[a_part * (A_ELEMS / 2) + kp][a_row] = f32tof16(vals[2 * kp]) | (f32tof16(vals[2 * kp + 1]) << 16);
        }
#else
        [unroll] for (uint ki = 0; ki < A_ELEMS; ki++) {
            Atile[a_part * A_ELEMS + ki][a_row] = vals[ki];
        }
#endif
        }
#if BT_BVEC && !defined(SRC1_F16)
        [unroll] for (uint i4 = 0; i4 < B_ELEMS / 4; i4++) {
            const uint ki0 = b_part * B_ELEMS + 4 * i4;
            float4 bv = float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b_ok) {
                bv = asfloat(src1.Load4((b_base + kt + ki0) * 4));
            }
#if HALF_ON
            Btile[ki0 / 2][b_col] = f32tof16(bv.x) | (f32tof16(bv.y) << 16);
            Btile[ki0 / 2 + 1][b_col] = f32tof16(bv.z) | (f32tof16(bv.w) << 16);
#else
            Btile[ki0][b_col] = bv.x;
            Btile[ki0 + 1][b_col] = bv.y;
            Btile[ki0 + 2][b_col] = bv.z;
            Btile[ki0 + 3][b_col] = bv.w;
#endif
        }
#else
        [unroll] for (uint i = 0; i < B_ELEMS; i++) {
            const uint ki = b_part * B_ELEMS + i;
#if defined(SRC1_F16)
            uint bits;
            LOAD_U16_UNALIGNED(src1, (b_base + kt + ki) * 2, bits);
            Btile[ki][b_col] = b_ok ? f16tof32(bits) : 0.0f;
#else
            Btile[ki][b_col] = b_ok ? LOAD_F32(src1, b_base + kt + ki) : 0.0f;
#endif
        }
#endif
        GroupMemoryBarrierWithGroupSync();

#if HALF_ON
        // exp1443: [loop] here: FXC O3 2.4 s per variant instead of > 5 min with the 16 steps unrolled (S80 PC)
        [loop] for (uint kp = 0; kp < TILE_K / 2; kp++) {
            uint a2[REG_M], b2[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a2[im2] = Atile[kp][BT_ROW(im2)];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b2[in2] = Btile[kp][BT_COL(in2)];
            }
            [unroll] for (uint hh = 0; hh < 2; hh++) {
                float a[REG_M], b[REG_N];
                [unroll] for (uint im5 = 0; im5 < REG_M; im5++) {
                    a[im5] = f16tof32(hh == 0 ? (a2[im5] & 0xFFFFu) : (a2[im5] >> 16));
                }
                [unroll] for (uint in5 = 0; in5 < REG_N; in5++) {
                    b[in5] = f16tof32(hh == 0 ? (b2[in5] & 0xFFFFu) : (b2[in5] >> 16));
                }
                [unroll] for (uint im6 = 0; im6 < REG_M; im6++) {
                    [unroll] for (uint in6 = 0; in6 < REG_N; in6++) {
                        acc[im6][in6] += a[im6] * b[in6];
                    }
                }
            }
        }
#else
        [unroll] for (uint kk = 0; kk < TILE_K; kk++) {
            float a[REG_M], b[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a[im2] = Atile[kk][BT_ROW(im2)];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b[in2] = Btile[kk][BT_COL(in2)];
            }
            [unroll] for (uint im3 = 0; im3 < REG_M; im3++) {
                [unroll] for (uint in3 = 0; in3 < REG_N; in3++) {
                    acc[im3][in3] += a[im3] * b[in3];
                }
            }
        }
#endif
        GroupMemoryBarrierWithGroupSync();
    }

    const uint dst_base = offset_dst + dst3_idx * (m * n * ne2) + dst2_idx * (m * n);
    [unroll] for (uint jn4 = 0; jn4 < REG_N; jn4++) {
        const uint c = col0 + BT_COL(jn4);
        if (c >= n) {
            continue;
        }
        [unroll] for (uint im4 = 0; im4 < REG_M; im4++) {
            const uint r = row0 + BT_ROW(im4);
            if (r < m) {
#if defined(DST_S1)
                STORE_F32(dst, dst_base + c * dst_ld + r, acc[im4][jn4]);
#else
                STORE_F32(dst, dst_base + c * m + r, acc[im4][jn4]);
#endif
            }
        }
    }
}
#else   // BIG_TILE
#ifndef TILE_M
#define TILE_M 64
#endif
#define TILE_N 32
#define TILE_K 32

// 256 threads as a 16 x 16 grid; each thread owns 4 rows and 2 columns of the output tile
#define TH_X 16
#define TH_Y 16
#define REG_M (TILE_M / TH_Y)
#define REG_N (TILE_N / TH_X)
#define NTHREADS (TH_X * TH_Y)

#define src1  UAV_SLOT(0)
#define src0  UAV_SLOT(1)
#define dst   UAV_SLOT(2)
#if defined(MMID)
#define scratch  UAV_SLOT(3)
#endif

cbuffer Params : register(b0) {
    uint offset_src0;
    uint offset_src1;
    uint offset_dst;
    uint m;           // rows of src0 / dst
    uint n;           // columns of src1 / dst
    uint k;           // shared dimension
    uint stride_01;   // src0 row stride, elements or blocks
    uint stride_02;
    uint stride_03;
    uint stride_11;   // src1 column stride, elements
    uint stride_12;
    uint stride_13;
    uint ne2;         // dst dim 2
    uint broadcast2;  // src1 dim 2 / src0 dim 2
    uint broadcast3;
    uint n_batches;   // dst ne2 * ne3; the dispatch is rounded up to a 2D grid, so it can overshoot
#if defined(MMID)
    uint n_used;      // ids->ne[0]
    uint ne11;        // src1->ne[1]; the src1 row of slot s is s % ne11
    uint dst_s1;      // dst->nb[1] in elements
    uint dst_s2;      // dst->nb[2] in elements
    uint list_base;   // first list entry in scratch
#endif
#if defined(DST_S1)
    uint dst_ld;      // dst column stride in elements: a segmented weight part writes a row slice of dst (exp1032)
#endif
    uint nwg_x;
};

groupshared float Atile[TILE_K][TILE_M];
groupshared float Btile[TILE_K][TILE_N];

#if !defined(SRC0_F32) && !defined(SRC0_F16) && !defined(SRC0_Q8_0) && !defined(SRC0_Q4_0) && \
    !defined(SRC0_Q4_K) && !defined(SRC0_Q6_K)
// dot_row with lane = block number and a TPR above any block count runs its loop once, for that
// block only. ACC then writes each value straight into the Atile column of this thread.
#define TILED_DOT_ROW
#define TPR 0x1000000u
#define MAX_COLS 1
static uint g_row;
#define ACC(a, kidx) { Atile[(kidx) % TILE_K][g_row] = (a); }
#include "dequant_row.hlsli"
#endif

#if defined(SRC1_F16)
float load_src1(uint i) {
    uint bits;
    LOAD_U16_UNALIGNED(src1, i * 2, bits);
    return f16tof32(bits);
}
#else
float load_src1(uint i) {
    return LOAD_F32(src1, i);
}
#endif

// Dequantize the TILE_K elements of one src0 row starting at element k0 into vals[0..TILE_K-1].
// row_base is the row's offset in elements (float types) or blocks (quant types). k0 is a multiple of
// TILE_K, so for the block types it lands exactly on a block or K-quant sub-block boundary.
void load_a_row(uint row_base, uint k0, out float vals[TILE_K]) {
#if defined(SRC0_F32)
#if defined(K_TAIL)
    if (k0 + TILE_K > k) {
        [unroll] for (uint i = 0; i < TILE_K; i++) {
            vals[i] = (k0 + i < k) ? LOAD_F32(src0, row_base + k0 + i) : 0.0f;
        }
        return;
    }
#endif
    [unroll] for (uint i = 0; i < TILE_K; i += 4) {
        const uint4 w = src0.Load4((row_base + k0 + i) * 4);
        vals[i + 0] = asfloat(w.x);
        vals[i + 1] = asfloat(w.y);
        vals[i + 2] = asfloat(w.z);
        vals[i + 3] = asfloat(w.w);
    }
#elif defined(SRC0_F16)
#if defined(K_TAIL)
    if (k0 + TILE_K > k) {
        [unroll] for (uint i = 0; i < TILE_K; i++) {
            uint bits = 0;
            if (k0 + i < k) {
                LOAD_U16_UNALIGNED(src0, (row_base + k0 + i) * 2, bits);
            }
            vals[i] = f16tof32(bits);
        }
        return;
    }
#endif
    [unroll] for (uint i = 0; i < TILE_K; i += 2) {
        uint w;
        LOAD_U32_UNALIGNED(src0, (row_base + k0 + i) * 2, w);
        vals[i + 0] = f16tof32(w & 0xFFFFu);
        vals[i + 1] = f16tof32(w >> 16);
    }
#elif defined(SRC0_Q8_0)
    // block: f16 d, 32 int8
    {
        const uint base = (row_base + k0 / 32) * 34;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base, dbits);
        const float d = f16tof32(dbits);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[j * 4 + b] = (float) sbyte_of(q, b) * d;
            }
        }
    }
#elif defined(SRC0_Q4_0)
    // block: f16 d, 16 bytes of nibbles; low nibbles are elements 0..15, high nibbles 16..31
    {
        const uint base = (row_base + k0 / 32) * 18;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base, dbits);
        const float d = f16tof32(dbits);
        [unroll] for (uint j = 0; j < 4; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, base + 2 + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                const uint byte = byte_of(q, b);
                vals[j * 4 + b]      = ((float) (byte & 0xFu) - 8.0f) * d;
                vals[16 + j * 4 + b] = ((float) (byte >> 4) - 8.0f) * d;
            }
        }
    }
#elif defined(SRC0_Q4_K)
    // super-block of 256: f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles.
    // sub-block s (32 values): pair s/2 uses bytes 16 + 32*(s/2), low nibbles for even s, high for odd s.
    {
        const uint blk  = k0 / 256;
        const uint s    = (k0 % 256) / 32;
        const uint base = (row_base + blk) * 144;
        uint w;
        LOAD_U32_UNALIGNED(src0, base, w);
        const float d    = f16tof32(w & 0xFFFFu);
        const float dmin = f16tof32(w >> 16);
        uint sc0, sc1, sc2;
        LOAD_U32_UNALIGNED(src0, base + 4, sc0);
        LOAD_U32_UNALIGNED(src0, base + 8, sc1);
        LOAD_U32_UNALIGNED(src0, base + 12, sc2);
        uint sc, mn;
        if (s < 4) {
            sc = byte_of(sc0, s) & 63u;
            mn = byte_of(sc1, s) & 63u;
        } else {
            sc = (byte_of(sc2, s - 4) & 0xFu) | ((byte_of(sc0, s - 4) >> 6) << 4);
            mn = (byte_of(sc2, s - 4) >> 4) | ((byte_of(sc1, s - 4) >> 6) << 4);
        }
        const float dl    = d * (float) sc;
        const float ml    = dmin * (float) mn;
        const uint  shift = (s & 1u) * 4u;
        const uint  qbase = base + 16 + 32 * (s / 2);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint q;
            LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
            [unroll] for (uint b = 0; b < 4; b++) {
                vals[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
            }
        }
    }
#elif defined(SRC0_Q6_K)
    // super-block of 256: 128 bytes ql, 64 bytes qh, 16 int8 scales, f16 d.
    // sub-block s: half h = s/4 (128 values), t = s%4 selects the quarter inside the half.
    // The 16 scales are one per 16 values, so a sub-block of 32 uses two of them.
    {
        const uint blk  = k0 / 256;
        const uint s    = (k0 % 256) / 32;
        const uint h    = s / 4;
        const uint t    = s % 4;
        const uint base = (row_base + blk) * 210;
        uint dbits;
        LOAD_U16_UNALIGNED(src0, base + 208, dbits);
        const float d = f16tof32(dbits);
        const uint  ql_base = base + 64 * h + 32 * (t & 1u);
        const uint  qh_base = base + 128 + 32 * h;
        const uint  sc_base = base + 192 + 8 * h + 2 * t;
        const uint  lshift  = (t >> 1) * 4u;
        const uint  hshift  = t * 2u;
        uint scw;
        LOAD_U32_UNALIGNED(src0, sc_base, scw);
        const float d0 = d * (float) sbyte_of(scw, 0);
        const float d1 = d * (float) sbyte_of(scw, 1);
        [unroll] for (uint j = 0; j < 8; j++) {
            uint ql, qh;
            LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, ql);
            LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, qh);
            const float dsc = (j < 4) ? d0 : d1;
            [unroll] for (uint b = 0; b < 4; b++) {
                const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
                vals[j * 4 + b] = dsc * (float) q;
            }
        }
    }
#endif
}

#if defined(SRC0_F32) || defined(SRC0_F16) || defined(SRC0_Q8_0) || defined(SRC0_Q4_0) || defined(SRC0_Q4_K) || defined(SRC0_Q6_K)
// A_STAGE4: all 256 threads stage the A tile, 4 threads per src0 row, 8 values each (instead of 64 threads
// doing a whole row alone while the other 192 wait at the barrier)
#define A_STAGE4
#define A_PER_ROW (NTHREADS / TILE_M)
#if A_PER_ROW * TILE_M != NTHREADS || (A_PER_ROW != 1 && A_PER_ROW != 2 && A_PER_ROW != 4)
#error A_STAGE4 needs NTHREADS / TILE_M to be 1, 2 or 4
#endif

// element index inside the 32-value block of value i (0..7) of part p (0..3)
uint a_elem(uint p, uint i) {
#if defined(SRC0_Q4_0)
    return (i < 4) ? (p * 4 + i) : (16 + p * 4 + (i - 4));
#else
    return p * 8 + i;
#endif
}

void load_a_part(uint row_base, uint k0, uint p, out float v[8]) {
#if defined(K_TAIL) && (defined(SRC0_F32) || defined(SRC0_F16))
    if (k0 + p * 8 + 8 > k) {
        [unroll] for (uint i = 0; i < 8; i++) {
            const uint kk = k0 + p * 8 + i;
#if defined(SRC0_F32)
            v[i] = (kk < k) ? LOAD_F32(src0, row_base + kk) : 0.0f;
#else
            uint bits = 0;
            if (kk < k) {
                LOAD_U16_UNALIGNED(src0, (row_base + kk) * 2, bits);
            }
            v[i] = f16tof32(bits);
#endif
        }
        return;
    }
#endif
#if defined(SRC0_F32)
    const uint4 w0 = src0.Load4((row_base + k0 + p * 8) * 4);
    const uint4 w1 = src0.Load4((row_base + k0 + p * 8 + 4) * 4);
    v[0] = asfloat(w0.x); v[1] = asfloat(w0.y); v[2] = asfloat(w0.z); v[3] = asfloat(w0.w);
    v[4] = asfloat(w1.x); v[5] = asfloat(w1.y); v[6] = asfloat(w1.z); v[7] = asfloat(w1.w);
#elif defined(SRC0_F16) && defined(F16_AL)
    // exp1173: the host set F16_AL only when every row starts 4-byte aligned -> one 16-byte load for the 8 values
    const uint4 w = src0.Load4((row_base + k0 + p * 8) * 2);
    v[0] = f16tof32(w.x & 0xFFFFu); v[1] = f16tof32(w.x >> 16);
    v[2] = f16tof32(w.y & 0xFFFFu); v[3] = f16tof32(w.y >> 16);
    v[4] = f16tof32(w.z & 0xFFFFu); v[5] = f16tof32(w.z >> 16);
    v[6] = f16tof32(w.w & 0xFFFFu); v[7] = f16tof32(w.w >> 16);
#elif defined(SRC0_F16)
    [unroll] for (uint i = 0; i < 8; i += 2) {
        uint w;
        LOAD_U32_UNALIGNED(src0, (row_base + k0 + p * 8 + i) * 2, w);
        v[i + 0] = f16tof32(w & 0xFFFFu);
        v[i + 1] = f16tof32(w >> 16);
    }
#elif defined(SRC0_Q8_0)
    const uint base = (row_base + k0 / 32) * 34;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base, dbits);
    const float d = f16tof32(dbits);
    [unroll] for (uint j = 0; j < 2; j++) {
        uint q;
        LOAD_U32_UNALIGNED(src0, base + 2 + 8 * p + 4 * j, q);
        [unroll] for (uint b = 0; b < 4; b++) {
            v[j * 4 + b] = (float) sbyte_of(q, b) * d;
        }
    }
#elif defined(SRC0_Q4_K)
    // same sub-block decode as load_a_row; part p covers elements p*8..p*8+7, i.e. 4-byte groups 2p and 2p+1
    const uint blk  = k0 / 256;
    const uint sb   = (k0 % 256) / 32;
    const uint base = (row_base + blk) * 144;
    uint w;
    LOAD_U32_UNALIGNED(src0, base, w);
    const float d    = f16tof32(w & 0xFFFFu);
    const float dmin = f16tof32(w >> 16);
    uint sc0, sc1, sc2;
    LOAD_U32_UNALIGNED(src0, base + 4, sc0);
    LOAD_U32_UNALIGNED(src0, base + 8, sc1);
    LOAD_U32_UNALIGNED(src0, base + 12, sc2);
    uint sc, mn;
    if (sb < 4) {
        sc = byte_of(sc0, sb) & 63u;
        mn = byte_of(sc1, sb) & 63u;
    } else {
        sc = (byte_of(sc2, sb - 4) & 0xFu) | ((byte_of(sc0, sb - 4) >> 6) << 4);
        mn = (byte_of(sc2, sb - 4) >> 4) | ((byte_of(sc1, sb - 4) >> 6) << 4);
    }
    const float dl    = d * (float) sc;
    const float ml    = dmin * (float) mn;
    const uint  shift = (sb & 1u) * 4u;
    const uint  qbase = base + 16 + 32 * (sb / 2) + 8 * p;
    [unroll] for (uint j = 0; j < 2; j++) {
        uint q;
        LOAD_U32_UNALIGNED(src0, qbase + 4 * j, q);
        [unroll] for (uint b = 0; b < 4; b++) {
            v[j * 4 + b] = dl * (float) ((byte_of(q, b) >> shift) & 0xFu) - ml;
        }
    }
#elif defined(SRC0_Q6_K)
    const uint blk  = k0 / 256;
    const uint sb   = (k0 % 256) / 32;
    const uint h    = sb / 4;
    const uint t    = sb % 4;
    const uint base = (row_base + blk) * 210;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base + 208, dbits);
    const float d = f16tof32(dbits);
    const uint  ql_base = base + 64 * h + 32 * (t & 1u) + 8 * p;
    const uint  qh_base = base + 128 + 32 * h + 8 * p;
    const uint  sc_base = base + 192 + 8 * h + 2 * t;
    const uint  lshift  = (t >> 1) * 4u;
    const uint  hshift  = t * 2u;
    uint scw;
    LOAD_U32_UNALIGNED(src0, sc_base, scw);
    const float dsc = d * (float) sbyte_of(scw, p < 2 ? 0 : 1);
    [unroll] for (uint j = 0; j < 2; j++) {
        uint ql, qh;
        LOAD_U32_UNALIGNED(src0, ql_base + 4 * j, ql);
        LOAD_U32_UNALIGNED(src0, qh_base + 4 * j, qh);
        [unroll] for (uint b = 0; b < 4; b++) {
            const int q = (int) (((byte_of(ql, b) >> lshift) & 0xFu) | (((byte_of(qh, b) >> hshift) & 3u) << 4)) - 32;
            v[j * 4 + b] = dsc * (float) q;
        }
    }
#else // SRC0_Q4_0
    const uint base = (row_base + k0 / 32) * 18;
    uint dbits;
    LOAD_U16_UNALIGNED(src0, base, dbits);
    const float d = f16tof32(dbits);
    uint q;
    LOAD_U32_UNALIGNED(src0, base + 2 + 4 * p, q);
    [unroll] for (uint b = 0; b < 4; b++) {
        const uint byte = byte_of(q, b);
        v[b]     = ((float) (byte & 0xFu) - 8.0f) * d;
        v[4 + b] = ((float) (byte >> 4) - 8.0f) * d;
    }
#endif
}
#endif

[numthreads(NTHREADS, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
    const uint tx        = tid % TH_X;          // column group
    const uint ty        = tid / TH_X;          // row group
    const uint wg_linear = gid.y * nwg_x + gid.x;

    const uint tiles_m = (m + TILE_M - 1) / TILE_M;
    // staging: threads 0..TILE_M-1 take one src0 row each, so a row is dequantized exactly once;
    // all NTHREADS threads share the src1 tile, 8 threads per column, 4 values each
    const uint b_col  = tid / 8;
    const uint b_part = tid % 8;

#if defined(MMID)
    // workgroups past the tile count do no work. They do not return early: on the MTT S80 an early
    // return before the barriers gave wrong results. Their k loop runs zero times instead.
    const uint row0    = (wg_linear % tiles_m) * TILE_M;
    const uint ct      = wg_linear / tiles_m;
    const bool active  = ct < scratch.Load(0);
    uint3      tile    = uint3(0, 0, 0);
    if (active) {
        tile = scratch.Load3((1 + 3 * ct) * 4);
    }
#if defined(GGML_D3D11)
    // FXC refuses barriers in a loop whose count comes from a buffer load (X3663); inactive workgroups
    // run the full loop on tile 0 and store nothing (n_cols is 0)
    const uint k_end   = k;
#else
    const uint k_end   = active ? k : 0;
#endif
    const bool skip_tile = (tile.x & 0x80000000u) != 0;   // pairs with id -1 (upstream #26631): computed on expert 0, stored as zero
    const uint a_batch = offset_src0 + (tile.x & 0x7fffffffu) * stride_02;
    const uint n_cols  = tile.z;
    const bool b_ok    = b_col < n_cols;
    uint       b_base  = 0;
    if (b_ok) {
        const uint pair = scratch.Load((list_base + tile.y + b_col) * 4);
        b_base = offset_src1 + ((pair % n_used) % ne11) * stride_11 + (pair / n_used) * stride_12;
    }
#else
    const uint tiles_n = (n + TILE_N - 1) / TILE_N;
    const uint tile_id = wg_linear % (tiles_m * tiles_n);
    const uint batch   = wg_linear / (tiles_m * tiles_n);

    if (batch >= n_batches) {
        return;
    }
    const uint batches2  = ne2;
    const uint dst2_idx  = batch % batches2;
    const uint dst3_idx  = batch / batches2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

    const uint row0 = (tile_id % tiles_m) * TILE_M;
    const uint col0 = (tile_id / tiles_m) * TILE_N;

    const uint a_batch = offset_src0 + src03_idx * stride_03 + src02_idx * stride_02;
    const uint b_batch = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12;
    const uint k_end   = k;
    const bool b_ok    = col0 + b_col < n;
    const uint b_base  = b_batch + (col0 + b_col) * stride_11;
#endif

    float acc[REG_M][REG_N];
    [unroll] for (uint im = 0; im < REG_M; im++) {
        [unroll] for (uint jn = 0; jn < REG_N; jn++) {
            acc[im][jn] = 0.0f;
        }
    }

    for (uint kt = 0; kt < k_end; kt += TILE_K) {
#if defined(A_STAGE4)
        {
            const uint ar = tid / A_PER_ROW;
            const uint r  = row0 + ar;
            [unroll] for (uint ps = 0; ps < 4 / A_PER_ROW; ps++) {
                const uint ap = tid % A_PER_ROW + ps * A_PER_ROW;
                float v[8];
                if (r < m) {
                    load_a_part(a_batch + r * stride_01, kt, ap, v);
                } else {
                    [unroll] for (uint z = 0; z < 8; z++) {
                        v[z] = 0.0f;
                    }
                }
                [unroll] for (uint zi = 0; zi < 8; zi++) {
                    Atile[a_elem(ap, zi)][ar] = v[zi];
                }
            }
        }
#else
        if (tid < TILE_M) {
            const uint r = row0 + tid;
#if defined(TILED_DOT_ROW)
            if (r < m) {
                uint  src1_base[MAX_COLS];
                float unused[MAX_COLS];
                src1_base[0] = 0;
                unused[0]    = 0.0f;
                g_row        = tid;
                dot_row(src0, a_batch + r * stride_01, kt / 32, 0, src1_base, unused);
            } else {
                [unroll] for (uint z = 0; z < TILE_K; z++) {
                    Atile[z][tid] = 0.0f;
                }
            }
#else
            float vals[TILE_K];
            if (r < m) {
                load_a_row(a_batch + r * stride_01, kt, vals);
            } else {
                [unroll] for (uint z = 0; z < TILE_K; z++) {
                    vals[z] = 0.0f;
                }
            }
            [unroll] for (uint ki = 0; ki < TILE_K; ki++) {
                Atile[ki][tid] = vals[ki];
            }
#endif
        }
#endif
        [unroll] for (uint i = 0; i < 4; i++) {
            const uint ki = b_part * 4 + i;
            #if defined(K_TAIL)
            Btile[ki][b_col] = (b_ok && kt + ki < k) ? load_src1(b_base + kt + ki) : 0.0f;
#else
            Btile[ki][b_col] = b_ok ? load_src1(b_base + kt + ki) : 0.0f;
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint kk = 0; kk < TILE_K; kk++) {
            float a[REG_M], b[REG_N];
            [unroll] for (uint im2 = 0; im2 < REG_M; im2++) {
                a[im2] = Atile[kk][ty * REG_M + im2];
            }
            [unroll] for (uint in2 = 0; in2 < REG_N; in2++) {
                b[in2] = Btile[kk][tx * REG_N + in2];
            }
            [unroll] for (uint im3 = 0; im3 < REG_M; im3++) {
                [unroll] for (uint in3 = 0; in3 < REG_N; in3++) {
                    acc[im3][in3] += a[im3] * b[in3];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

#if !defined(MMID)
    const uint dst_base = offset_dst + dst3_idx * (m * n * batches2) + dst2_idx * (m * n);
#endif
    [unroll] for (uint im4 = 0; im4 < REG_M; im4++) {
        const uint r = row0 + ty * REG_M + im4;
        if (r >= m) {
            continue;
        }
        [unroll] for (uint in4 = 0; in4 < REG_N; in4++) {
#if defined(MMID)
            const uint j = tx * REG_N + in4;
            if (j < n_cols) {
                const uint pair = scratch.Load((list_base + tile.y + j) * 4);
                STORE_F32(dst, offset_dst + (pair % n_used) * dst_s1 + (pair / n_used) * dst_s2 + r, skip_tile ? 0.0f : acc[im4][in4]);
            }
#else
            const uint c = col0 + tx * REG_N + in4;
            if (c < n) {
#if defined(DST_S1)
                STORE_F32(dst, dst_base + c * dst_ld + r, acc[im4][in4]);
#else
                STORE_F32(dst, dst_base + c * m + r, acc[im4][in4]);
#endif
            }
#endif
        }
    }
}
#endif   // BIG_TILE
