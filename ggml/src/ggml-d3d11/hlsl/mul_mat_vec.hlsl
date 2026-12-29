#include "common.hlsli"

// dst[row, col] = sum_k src0[row, k] * src1[col, k] (+ addend[row, col]) for up to MAX_COLS columns per dispatch.
// One dispatch can serve N_MATS (1..3) matrices that share src1 (q/k/v projections, ffn up/gate): every
// matrix gets its own range of workgroups starting at wg_start_M. A workgroup handles ROWS = WG_SIZE / TPR
// rows: TPR threads share one row and stride over k in units (4 elements for float types, one block or
// sub-block of 32 for quant types). The reduction is a groupshared tree inside each TPR block, so it does
// not depend on the wave size.
// defines: MMID (indirect per-expert product, see ggml_mul_mat_id), SRC0_{F32,F16,BF16,MXFP4,IQ2_S,IQ3_S,Q4_0,Q4_1,Q5_0,Q5_1,Q8_0,IQ4_NL,Q2_K,Q3_K,Q4_K,Q5_K,Q6_K,IQ4_XS}, TPR (power of two, 1..WG_SIZE), N_MATS (1..3), ONE_COL (single-column
//          products: no per-element column loop),
//          SRC1_F16 (f16 columns instead of f32),
//          FUSE_ADD (per-matrix optional addend, broadcast over dims 1..3 like ggml_add)
// src0 offsets/strides are in elements for float types and in blocks for quant types.

#define MAX_COLS 4

#define ROWS (WG_SIZE / TPR)
#if defined(SPLIT_S)
#if defined(FUSE_GLU)
#define ROW_SPAN 16                // exp1564: row r = 0 is the gate matrix, r = 1 the up matrix
#else
#define ROW_SPAN (16 * SPLIT_M)   // exp1536
#endif
#else
#define ROW_SPAN ROWS
#endif

// exp1641: slots bound through a read-only view (ALIAS_n=sn, SRV_W: the weights)
#if defined(SRV_VIEWS)
ByteAddressBuffer g_uavs0 : register(t0);
ByteAddressBuffer g_uavs1 : register(t1);
ByteAddressBuffer g_uavs4 : register(t4);
ByteAddressBuffer g_uavs7 : register(t7);
#endif
#if defined(SRV_W)
#define WBUF_T ByteAddressBuffer
#else
#define WBUF_T RWByteAddressBuffer
#endif
#define src1    UAV_SLOT(0)
#define src0_0  UAV_SLOT(1)
#define dst_0   UAV_SLOT(2)
#define add_0   UAV_SLOT(3)
#if defined(MMID)
// MUL_MAT_ID: one expert matrix per id, N_MATS is always 1 and the add slot is unused
#define ids     UAV_SLOT(4)
#endif
#if N_MATS >= 2
#define src0_1  UAV_SLOT(4)
#define dst_1   UAV_SLOT(5)
#define add_1   UAV_SLOT(6)
#endif
#if N_MATS >= 3
#define src0_2  UAV_SLOT(7)
#define dst_2   UAV_SLOT(8)
#define add_2   UAV_SLOT(9)
#endif

#define MAT_PARAMS(M) \
    uint offset_src0_##M; \
    uint offset_dst_##M; \
    uint m_##M; \
    uint stride_01_##M; \
    uint stride_02_##M; \
    uint stride_03_##M; \
    uint add_flag_##M; \
    uint offset_add_##M; \
    uint add_ne1_##M; \
    uint add_ne2_##M; \
    uint add_ne3_##M; \
    uint add_s1_##M; \
    uint add_s2_##M; \
    uint add_s3_##M;

cbuffer Params : register(b0) {
    uint offset_src1;
    uint n;
    uint k;
    uint stride_11;
    uint stride_12;
    uint stride_13;
    uint bs02;
    uint bs03;
    uint broadcast2;
    uint broadcast3;
    uint col0;        // first column of this chunk; a dispatch covers columns col0 .. col0 + MAX_COLS - 1
    uint wg_start_1;  // first workgroup of matrix 1 (unused when N_MATS < 2)
    uint wg_start_2;  // first workgroup of matrix 2 (unused when N_MATS < 3)
    MAT_PARAMS(0)
    MAT_PARAMS(1)
    MAT_PARAMS(2)
#if defined(W_REM)
    uint rem_0, rem_1, rem_2;   // exp1568: bytes between the block grid of the binding and the first block of the weights
#endif
#if defined(MMID)
    uint offset_ids;
    uint ids_s1;      // ids->nb[1] in elements
    uint n_used;      // ids->ne[0]
    uint b_ne1;       // src1->ne[1], the id slot is taken modulo this
    uint dst_s1;      // dst->nb[1] in elements
    uint dst_s2;      // dst->nb[2] in elements
#endif
    uint nwg_x;
};

#if defined(SPLIT_S)
groupshared float split_part[SPLIT_M * WG_SIZE];
#elif TPR > 1
groupshared float partial[MAX_COLS][WG_SIZE];
#endif

// exp1105 part 8: SRC1_LDS = k; the single src1 column of the workgroup in groupshared, loaded once (TPR = 1 rows read it k times)
#if defined(SRC1_LDS)
groupshared float4 src1_lds[(SRC1_LDS + 3) / 4];
static uint src1_lds_base;
#define SRC1_LOAD4(a) asuint(src1_lds[((a) - src1_lds_base) >> 4])
#else
#define SRC1_LOAD4(a) src1.Load4(a)
#endif

// src1 columns are f32 unless SRC1_F16 is set (the vision tower multiplies two f16 tensors)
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

// accumulate one value of src0 (already dequantized) against every column of src1
#if defined(ONE_COL)
#define ACC(a, kidx) { acc[0] += (a) * load_src1(src1_base[0] + (kidx)); }
#else
#define ACC(a, kidx) { \
    [unroll] for (uint _c = 0; _c < MAX_COLS; _c++) { \
        if (_c < ncols) { acc[_c] += (a) * load_src1(src1_base[_c] + (kidx)); } \
    } \
}
#endif

#include "dequant_row.hlsli"

#if defined(SPLIT_S)
// exp1536, exp1537: one column. 128 threads cover 256 columns of 16 rows (8 threads per row, 32 weights each), the SPLIT_S groups of 128 threads
// take every SPLIT_S-th piece of 256 columns. A thread does SPLIT_M rows with the same 32 src1 values. The bits of the weights are masked but not
// shifted (shifts are slow on the MTT S80): one sum per byte position, scaled once at the end.
static const uint4  SPLIT_B  = uint4(1u, 0x100u, 0x10000u, 0x1000000u);
static const float4 SPLIT_P0 = float4(1.0f, 1.0f / 256.0f, 1.0f / 65536.0f, 1.0f / 16777216.0f);
// sum of the masked bits (mask = same bits in all 4 bytes) of 16 bytes times 16 values, one sum per byte position
float4 split_sum(uint4 q, uint mask, float4 y[4]) {
    const uint4 m = SPLIT_B * mask;
    return (float4) (q.xxxx & m) * y[0] + (float4) (q.yyyy & m) * y[1] + (float4) (q.zzzz & m) * y[2] + (float4) (q.wwww & m) * y[3];
}
#if defined(W_REM)
#define W_REM_0 rem_0
#define W_REM_1 rem_1
#define W_REM_2 rem_2
#else
#define W_REM_0 0u
#define W_REM_1 0u
#define W_REM_2 0u
#endif
// one row: 32 weights of block u times the 32 src1 values ya, yc (sy0, sy1 = their sums)
float split_row(WBUF_T src0, uint rem, uint row_b, uint u, uint pc, float4 ya[4], float4 yc[4], float sy0, float sy1) {
    const uint blk = u / 8;
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint  pp = pc / 2, bs = 16 * (pp & 1u);
    const bool  hi = pp >= 2;
    const uint  m6 = hi ? 0xC0u : 0x3Fu, m4 = hi ? 0xFu : 0u;
    const float f6 = hi ? 0.25f : 1.0f;
    const uint  o0 = 64 * pp + 16 * (pc % 2), o1 = o0 + 32;          // the first of the two groups of 16 values
#elif defined(SRC0_Q6_K)
    const uint  h16 = pc & 1u, pl = (pc >> 1) & 1u, hf = pc >> 2;    // 16 of the 32 l, ql plane, half of the block
    const uint  o0 = 128 * hf + 32 * pl + 16 * h16, o1 = o0 + 64;
#else
    const uint  o0 = 32 * pc, o1 = o0 + 16;
#endif
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
#if defined(SRC0_Q4_K)
            const uint  base = (row_b + blk) * 144 + rem;
            const uint4 hd = src0.Load4(base), q = src0.Load4(base + 16 + 16 * pc);
#else
            const uint  base = (row_b + blk) * 176 + rem;
            const uint4 hd = src0.Load4(base), q = src0.Load4(base + 48 + 16 * pc), h = src0.Load4(base + 16 + 16 * (pc % 2));
#endif
            // the 6-bit scales and mins of the two sub-blocks 2 * pp and 2 * pp + 1
            const uint  hy = hd.y >> bs, hz = hd.z >> bs, hw = hd.w >> bs;
            const float sc0 = (float) (hy & m6) * f6 + (float) (hw & m4);
            const float sc1 = ((float) (hy & (m6 << 8)) * f6 + (float) (hw & (m4 << 8))) / 256.0f;
            const float mn0 = (float) (hz & m6) * f6 + (float) (hw & (m4 << 4)) / 16.0f;
            const float mn1 = ((float) (hz & (m6 << 8)) * f6 + (float) (hw & (m4 << 12)) / 16.0f) / 256.0f;
            float q0 = dot(split_sum(q, 0x0Fu, ya), SPLIT_P0), q1 = dot(split_sum(q, 0xF0u, yc), SPLIT_P0) / 16.0f;
#if defined(SRC0_Q5_K)
            // fifth bit: bit 2 * pp (2 * pp + 1) of the qh bytes, worth 16
            q0 += dot(split_sum(h, 1u << (2 * pp), ya), SPLIT_P0) * (16.0f / (float) (1u << (2 * pp)));
            q1 += dot(split_sum(h, 2u << (2 * pp), yc), SPLIT_P0) * (8.0f / (float) (1u << (2 * pp)));
#endif
            return f16tof32(hd.x & 0xFFFFu) * (sc0 * q0 + sc1 * q1) - f16tof32(hd.x >> 16) * (mn0 * sy0 + mn1 * sy1);
#elif defined(SRC0_Q6_K)
            const uint  base = (row_b + blk) * 210 + rem;
            const bool  ph = (base & 2u) != 0;   // blocks start on 2 bytes; all windows share the phase
            const uint  aq = (base + 64 * hf + 32 * pl + 16 * h16) & ~3u, ah = (base + 128 + 32 * hf + 16 * h16) & ~3u;
            uint4 q = src0.Load4(aq), h = src0.Load4(ah);
            const uint q4 = src0.Load(aq + 16), h4 = src0.Load(ah + 16);
            const uint3 ws = src0.Load3((base + 192 + 8 * hf) & ~3u);
            uint s0 = ws.x, s1 = ws.y;
            if (ph) {
                q  = (q >> 16) | (uint4(q.yzw, q4) << 16);
                h  = (h >> 16) | (uint4(h.yzw, h4) << 16);
                s0 = (ws.x >> 16) | (ws.y << 16);
                s1 = (ws.y >> 16) | (ws.z << 16);
            }
            uint dbits;
            LOAD_U16_UNALIGNED(src0, base + 208, dbits);
            // 4 bits from ql, 2 more (worth 16 and 32) from qh, minus 32
            const float fh = 16.0f / (float) (1u << (2 * pl));
            const float q0 = dot(split_sum(q, 0x0Fu, ya), SPLIT_P0) + dot(split_sum(h, 3u << (2 * pl), ya), SPLIT_P0) * fh - 32.0f * sy0;
            const float q1 = (dot(split_sum(q, 0xF0u, yc), SPLIT_P0) + dot(split_sum(h, 0x30u << (2 * pl), yc), SPLIT_P0) * fh) / 16.0f - 32.0f * sy1;
            const uint  is = 2 * pl + h16;
            return f16tof32(dbits) * ((float) sbyte_of(s0, is) * q0 + (float) sbyte_of(s1, is) * q1);
#else   // Q4_0
            const uint  base = (row_b + u) * 18 + rem, a0 = base & ~3u;
            const uint4 w = src0.Load4(a0), n = uint4(w.yzw, src0.Load(a0 + 16));
            const bool  odd = (base & 2u) != 0;
            const uint4 q = odd ? n : ((w >> 16) | (n << 16));
            const float d = f16tof32(odd ? (w.x >> 16) : (w.x & 0xFFFFu));
            return d * (dot(split_sum(q, 0x0Fu, ya), SPLIT_P0) + dot(split_sum(q, 0xF0u, yc), SPLIT_P0) / 16.0f - 8.0f * (sy0 + sy1));
#endif
}
void split_dot(WBUF_T src0, uint rem, uint row_base[SPLIT_M], uint wv, uint pc, uint y_base, inout float acc[SPLIT_M]) {
    uint r, j;
#if defined(SRC0_Q4_K) || defined(SRC0_Q5_K)
    const uint  pp = pc / 2, bs = 16 * (pp & 1u);
    const bool  hi = pp >= 2;
    const uint  m6 = hi ? 0xC0u : 0x3Fu, m4 = hi ? 0xFu : 0u;
    const float f6 = hi ? 0.25f : 1.0f;
    const uint  o0 = 64 * pp + 16 * (pc % 2), o1 = o0 + 32;          // the first of the two groups of 16 values
#elif defined(SRC0_Q6_K)
    const uint  h16 = pc & 1u, pl = (pc >> 1) & 1u, hf = pc >> 2;    // 16 of the 32 l, ql plane, half of the block
    const uint  o0 = 128 * hf + 32 * pl + 16 * h16, o1 = o0 + 64;
#else
    const uint  o0 = 32 * pc, o1 = o0 + 16;
#endif
    for (uint u = wv * 8 + pc; u < k / 32; u += 8 * SPLIT_S) {
        const uint blk = u / 8, y0 = (y_base + blk * 256 + o0) * 4, y1 = (y_base + blk * 256 + o1) * 4;
        float4 ya[4], yc[4];
        float  sy0 = 0.0f, sy1 = 0.0f;
        [unroll] for (j = 0; j < 4; j++) {
            ya[j] = asfloat(src1.Load4(y0 + 16 * j));
            yc[j] = asfloat(src1.Load4(y1 + 16 * j));
            sy0 += dot(ya[j], 1.0f);
            sy1 += dot(yc[j], 1.0f);
        }
#if defined(FUSE_GLU)
        acc[0] += split_row(src0_0, W_REM_0, row_base[0], u, pc, ya, yc, sy0, sy1);
        acc[1] += split_row(src0_1, W_REM_1, row_base[1], u, pc, ya, yc, sy0, sy1);
#else
        [unroll] for (r = 0; r < SPLIT_M; r++) { acc[r] += split_row(src0, rem, row_base[r], u, pc, ya, yc, sy0, sy1); }
#endif
    }
}
#endif

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint tid       = gtid.x;
    const uint lane      = tid % TPR;
    const uint wg_linear = gid.y * nwg_x + gid.x;

    // which matrix does this workgroup belong to (uniform per workgroup)
    uint mat = 0, wg_local = wg_linear;
#if N_MATS >= 2
    if (wg_linear >= wg_start_1) { mat = 1; wg_local = wg_linear - wg_start_1; }
#endif
#if N_MATS >= 3
    if (wg_linear >= wg_start_2) { mat = 2; wg_local = wg_linear - wg_start_2; }
#endif
    uint mrows, o_src0, o_dst, s01, s02, s03, add_flag, o_add, add_ne1, add_ne2, add_ne3, add_s1, add_s2, add_s3;
    SELECT_MAT(0);
#if N_MATS >= 2
    if (mat == 1) SELECT_MAT(1);
#endif
#if N_MATS >= 3
    if (mat == 2) SELECT_MAT(2);
#endif

    const uint row_groups = (mrows + ROW_SPAN - 1) / ROW_SPAN;
#if defined(SPLIT_S)
    const uint row        = (wg_local % row_groups) * ROW_SPAN + (tid % 128) / 8;   // the next rows of this thread: + 16 each
#else
    const uint row        = (wg_local % row_groups) * ROW_SPAN + tid / TPR;
#endif
#if defined(MMID)
    // one (id slot, token) pair per group of row groups; the id picks the expert matrix
    // the 2D fold rounds the group count up; the extra groups have no token. Keep them in range and drop
    // only their store - returning early before the groupshared barriers below gives wrong results here.
    // N_MATS is 1 for MMID, so wg_start_1 is free and carries ids->ne[1].
    const uint pair_raw  = wg_local / row_groups;
    const bool in_range  = pair_raw < n_used * wg_start_1;
    const uint pair      = in_range ? pair_raw : 0;
    const uint id_slot   = pair % n_used;
    const uint token     = pair / n_used;
    const int  expert_i  = (int) ids.Load((offset_ids + token * ids_s1 + id_slot) * 4);
    const bool skipped   = expert_i < 0;   // an id of -1 skips the slot: its dst row is zero (upstream #26631)
    const uint expert    = skipped ? 0u : (uint) expert_i;
    const uint ncols     = 1;
    const uint src0_base = o_src0 + expert * s02 + row * s01;
    uint src1_base[MAX_COLS];
    [unroll] for (uint c = 0; c < MAX_COLS; c++) {
        src1_base[c] = offset_src1 + token * stride_12 + (id_slot % b_ne1) * stride_11;
    }
#else
    const uint batch      = wg_local / row_groups;
    const uint batches2   = bs02 * broadcast2;
    if (batch >= batches2 * bs03 * broadcast3) {
        return;
    }
    const uint dst2_idx  = batch % batches2;
    const uint dst3_idx  = batch / batches2;
    const uint src02_idx = dst2_idx / broadcast2;
    const uint src03_idx = dst3_idx / broadcast3;

#if defined(ONE_COL) && !defined(MULTI_COL)
    const uint ncols     = 1;
#else
    const uint ncols     = min(MAX_COLS, n - col0);
#endif
    const uint src0_base = o_src0 + src03_idx * s03 + src02_idx * s02 + row * s01;
    uint src1_base[MAX_COLS];
    [unroll] for (uint c = 0; c < MAX_COLS; c++) {
        src1_base[c] = offset_src1 + dst3_idx * stride_13 + dst2_idx * stride_12 + (col0 + c) * stride_11;
    }
#if defined(SRC1_LDS)
    // the column is the same for every row of this workgroup (batch is uniform); the early return above is uniform too
    src1_lds_base = src1_base[0] * 4;
    for (uint li = tid; li < k / 4; li += WG_SIZE) {
        src1_lds[li] = asfloat(src1.Load4(src1_lds_base + li * 16));
    }
    GroupMemoryBarrierWithGroupSync();
#endif
#endif
#if defined(SPLIT_S)
    const uint wv = tid / 128, pc = tid % 8;
    uint  row_base[SPLIT_M], r, o;
    float acc[SPLIT_M];
    [unroll] for (r = 0; r < SPLIT_M; r++) {
        acc[r]      = 0.0f;
        row_base[r] = src0_base + (min(row + 16 * r, mrows - 1) - row) * s01;   // rows past the end repeat the last one and are not stored
    }
#if defined(FUSE_GLU)
    row_base[0] = offset_src0_0 + min(row, mrows - 1) * stride_01_0;
    row_base[1] = offset_src0_1 + min(row, mrows - 1) * stride_01_1;
#endif
    if (mat == 0) {
        split_dot(src0_0, W_REM_0, row_base, wv, pc, src1_base[0], acc);
    }
#if N_MATS >= 2
    else if (mat == 1) {
        split_dot(src0_1, W_REM_1, row_base, wv, pc, src1_base[0], acc);
    }
#endif
#if N_MATS >= 3
    else {
        split_dot(src0_2, W_REM_2, row_base, wv, pc, src1_base[0], acc);
    }
#endif
    // sum of the 8 threads of a row, then of the SPLIT_S groups
    [unroll] for (r = 0; r < SPLIT_M; r++) { split_part[r * WG_SIZE + tid] = acc[r]; }
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (o = 4; o > 0; o /= 2) {
        if (pc < o) {
            [unroll] for (r = 0; r < SPLIT_M; r++) { split_part[r * WG_SIZE + tid] += split_part[r * WG_SIZE + tid + o]; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#if SPLIT_S > 1
    [unroll] for (o = SPLIT_S / 2; o > 0; o /= 2) {
        if (pc == 0 && wv < o) {
            [unroll] for (r = 0; r < SPLIT_M; r++) { split_part[r * WG_SIZE + tid] += split_part[r * WG_SIZE + tid + 128 * o]; }
        }
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    if (tid < 128 && pc == 0) {
        const uint dst_base = o_dst + dst3_idx * (mrows * n * batches2) + dst2_idx * (mrows * n) + col0 * mrows;
#if defined(FUSE_GLU)
        if (row < mrows) {
            const float g = split_part[tid], up = split_part[WG_SIZE + tid];
#if FUSE_GLU == 2
            const float val = 0.79788456080286535587989211986876f * g * (1.0f + 0.044715f * g * g);   // GEGLU, as in glu.hlsl
            STORE_F32(dst_0, dst_base + row, 0.5f * g * (2.0f - 2.0f / (exp(2.0f * val) + 1.0f)) * up);
#else
            STORE_F32(dst_0, dst_base + row, g / (1.0f + exp(-g)) * up);
#endif
        }
#else
        [unroll] for (r = 0; r < SPLIT_M; r++) {
            const uint rw = row + 16 * r;
            if (rw < mrows) {
                float v = split_part[r * WG_SIZE + tid];
#if defined(FUSE_ADD)
                if (add_flag != 0) {
                    const uint add_idx = o_add + rw + (col0 % add_ne1) * add_s1 + (dst2_idx % add_ne2) * add_s2 + (dst3_idx % add_ne3) * add_s3;
                    if (mat == 0) { v += LOAD_F32(add_0, add_idx); }
#if N_MATS >= 2
                    else if (mat == 1) { v += LOAD_F32(add_1, add_idx); }
#endif
#if N_MATS >= 3
                    else { v += LOAD_F32(add_2, add_idx); }
#endif
                }
#endif
                if (mat == 0) { STORE_F32(dst_0, dst_base + rw, v); }
#if N_MATS >= 2
                else if (mat == 1) { STORE_F32(dst_1, dst_base + rw, v); }
#endif
#if N_MATS >= 3
                else { STORE_F32(dst_2, dst_base + rw, v); }
#endif
            }
        }
#endif   // FUSE_GLU
    }
}
#else   // SPLIT_S: the kernel above ends here
    float acc[MAX_COLS] = { 0, 0, 0, 0 };

    if (row < mrows) {
        if (mat == 0) {
            dot_row(src0_0, src0_base, lane, ncols, src1_base, acc);
        }
#if N_MATS >= 2
        else if (mat == 1) {
            dot_row(src0_1, src0_base, lane, ncols, src1_base, acc);
        }
#endif
#if N_MATS >= 3
        else {
            dot_row(src0_2, src0_base, lane, ncols, src1_base, acc);
        }
#endif
    }

#if TPR > 1
    // tree reduction inside each TPR block
    [unroll] for (uint c2 = 0; c2 < MAX_COLS; c2++) {
        partial[c2][tid] = acc[c2];
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint off = TPR / 2; off > 0; off /= 2) {
        if (lane < off) {
            [unroll] for (uint c3 = 0; c3 < MAX_COLS; c3++) {
                partial[c3][tid] += partial[c3][tid + off];
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float4 row_result = float4(partial[0][tid], partial[1][tid], partial[2][tid], partial[3][tid]);
#else
    // one thread per row: no shared memory and no barriers
    const float4 row_result = float4(acc[0], acc[1], acc[2], acc[3]);
#endif
#if defined(MMID)
    if (lane == 0 && row < mrows && in_range) {
        STORE_F32(dst_0, o_dst + token * dst_s2 + id_slot * dst_s1 + row, skipped ? 0.0f : row_result[0]);
    }
    return;
}
#else
    if (lane == 0 && row < mrows) {
        const uint dst_base = o_dst + dst3_idx * (mrows * n * batches2) + dst2_idx * (mrows * n);
        for (uint c4 = 0; c4 < ncols; c4++) {
            float v = row_result[c4];
#if defined(FUSE_ADD)
            if (add_flag != 0) {
                const uint add_idx = o_add + row + ((col0 + c4) % add_ne1) * add_s1 + (dst2_idx % add_ne2) * add_s2 +
                                     (dst3_idx % add_ne3) * add_s3;
                if (mat == 0) {
                    v += LOAD_F32(add_0, add_idx);
                }
#if N_MATS >= 2
                else if (mat == 1) {
                    v += LOAD_F32(add_1, add_idx);
                }
#endif
#if N_MATS >= 3
                else {
                    v += LOAD_F32(add_2, add_idx);
                }
#endif
            }
#endif
            const uint dst_idx = dst_base + (col0 + c4) * mrows + row;
            if (mat == 0) {
                STORE_F32(dst_0, dst_idx, v);
            }
#if N_MATS >= 2
            else if (mat == 1) {
                STORE_F32(dst_1, dst_idx, v);
            }
#endif
#if N_MATS >= 3
            else {
                STORE_F32(dst_2, dst_idx, v);
            }
#endif
        }
    }
}
#endif
#endif   // SPLIT_S
