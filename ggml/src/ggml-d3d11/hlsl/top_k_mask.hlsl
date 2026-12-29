#include "common.hlsli"

// TOP_K_MASK (exp1385): the sparse-attention mask of the indexer models (Qwen4, DeepSeek-V4), as upstream
// ggml_top_k_mask / CUDA top-k-mask.cu: dst row = -inf everywhere except the cells of the live picks
// (top_k entry p: its block of cells blocks[., p], or the cell p itself without blocks) and the extra cells,
// where it copies the mask. A pick is live when it is in range and its score (if any) is not -inf.
// One workgroup per dst row: fill the row with -inf, barrier, then one thread per pick / extra cell copies cells.
// A cell kept twice gets the same value, so the copies need no ordering. f16 cells are written with atomics on
// the 32-bit word (two cells share one, also across a row boundary when n_kv is odd); the fill uses whole words
// when the row is word aligned (ALIGNED).
// defines: F16 (else f32), ALIGNED (f16 only), HAS_SCORE, HAS_BLOCKS, HAS_EXTRA. All offsets and strides in elements
// of the tensor's own type.

#define mask_b    UAV_SLOT(0)
#define topk_b    UAV_SLOT(1)
#define score_b   UAV_SLOT(2)   // bound to the mask when unused
#define blocks_b  UAV_SLOT(3)   // bound to the mask when unused
#define extra_b   UAV_SLOT(4)   // bound to the mask when unused
#define dst       UAV_SLOT(5)

cbuffer Params : register(b0) {
    uint offset_mask;
    uint offset_topk;
    uint offset_score;
    uint offset_blocks;
    uint offset_extra;
    uint offset_dst;
    uint n_kv;
    uint ne1;
    uint ne2;
    uint m1;
    uint m2;
    uint m3;
    uint n_top;
    uint n_pick;
    uint n_blk;
    uint n_extra;
    uint sm1;
    uint sm2;
    uint sm3;
    uint sd1;
    uint sd2;
    uint sd3;
    uint sk0;
    uint sk1;
    uint sk2;
    uint sk3;
    uint ss0;
    uint ss1;
    uint ss2;
    uint ss3;
    uint sb0;
    uint sb1;
    uint se0;
    uint se1;
    uint se2;
    uint se3;
    uint nwg_x;
};

#if defined(F16)
#define NINF_BITS 0xFC00u
uint ld_cell(uint i) {
    return (mask_b.Load((i * 2) & ~3u) >> (((i * 2) & 2u) * 8u)) & 0xFFFFu;
}
void st_cell(uint i, uint v) {
    const uint sh = ((i * 2) & 2u) * 8u;
    dst.InterlockedAnd((i * 2) & ~3u, ~(0xFFFFu << sh));
    dst.InterlockedOr((i * 2) & ~3u, v << sh);
}
#else
#define NINF_BITS 0xFF800000u
uint ld_cell(uint i) {
    return mask_b.Load(i * 4);
}
void st_cell(uint i, uint v) {
    dst.Store(i * 4, v);
}
#endif

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID) {
    const uint ir = gid.x + nwg_x * gid.y;
    const uint i1 = ir % ne1;
    const uint i2 = (ir / ne1) % ne2;
    const uint i3 = ir / (ne1 * ne2);
    const uint tid = gtid.x;

    const uint mrow = offset_mask + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
    const uint drow = offset_dst + i1 * sd1 + i2 * sd2 + i3 * sd3;
    const uint krow = offset_topk + i1 * sk1 + i2 * sk2 + i3 * sk3;

    // fill the row with -inf
#if defined(F16) && defined(ALIGNED)
    for (uint w = tid; w < n_kv / 2; w += WG_SIZE) {
        dst.Store((drow + 2 * w) * 2, 0xFC00FC00u);
    }
#elif defined(F16)
    for (uint e = tid; e < n_kv; e += WG_SIZE) {
        st_cell(drow + e, NINF_BITS);
    }
#else
    for (uint e = tid; e < n_kv; e += WG_SIZE) {
        dst.Store((drow + e) * 4, NINF_BITS);
    }
#endif
    AllMemoryBarrierWithGroupSync();

    const float ninf = asfloat(0xFF800000u);
    for (uint i = tid; i < n_top + n_extra; i += WG_SIZE) {
        if (i >= n_top) {
#if defined(HAS_EXTRA)
            const int c = asint(extra_b.Load((offset_extra + (i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3) * 4));
            if (c >= 0 && (uint) c < n_kv) {
                st_cell(drow + (uint) c, ld_cell(mrow + (uint) c));
            }
#endif
            continue;
        }
        const int p = asint(topk_b.Load((krow + i * sk0) * 4));
        if (p < 0 || (uint) p >= n_pick) {
            continue;
        }
#if defined(HAS_SCORE)
        if (!(asfloat(score_b.Load((offset_score + (uint) p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3) * 4)) > ninf)) {
            continue;
        }
#endif
#if defined(HAS_BLOCKS)
        for (uint k = 0; k < n_blk; k++) {
            const int c = asint(blocks_b.Load((offset_blocks + k * sb0 + (uint) p * sb1) * 4));
            if (c >= 0 && (uint) c < n_kv) {
                st_cell(drow + (uint) c, ld_cell(mrow + (uint) c));
            }
        }
#else
        if ((uint) p < n_kv) {
            st_cell(drow + (uint) p, ld_cell(mrow + (uint) p));
        }
#endif
    }
}
