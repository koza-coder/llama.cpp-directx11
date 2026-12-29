#include "common.hlsli"

// dst *= scale: the weight scale of a MUL_MAT (one value, or one per output row, broadcast like ggml_mul) or, with MMID,
// of a MUL_MAT_ID (one value, one per expert, or one per output row and expert; the expert comes from ids)

#define dst    UAV_SLOT(0)
#define scale  UAV_SLOT(1)
#define ids    UAV_SLOT(2)

cbuffer Params : register(b0) {
    uint offset_dst;
    uint offset_scale;
    uint offset_ids;

    uint ne;
    uint ne0;
    uint ne1;
    uint ne2;
    uint stride_dst1;
    uint stride_dst2;
    uint stride_dst3;

    uint s_ne0;      // MMID: 1 = one value per output row and expert
    uint s_ne1;
    uint s_ne2;
    uint s_ne3;
    uint stride_s0;
    uint stride_s1;  // MMID: step from one expert to the next, 0 = one value for all
    uint stride_s2;
    uint stride_s3;

    uint stride_ids0;
    uint stride_ids1;

    uint nwg_x;
};

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint i = flat_index(gid, nwg_x);
    if (i >= ne) {
        return;
    }
    const uint i0 = i % ne0;
    i /= ne0;
    const uint i1 = i % ne1;
    i /= ne1;
    const uint i2 = i % ne2;
    const uint i3 = i / ne2;

#ifdef MMID
    const int expert = LOAD_I32(ids, offset_ids + i1 * stride_ids0 + i2 * stride_ids1);
    if (expert < 0) {
        return;   // the product left zeros here
    }
    const uint is = (uint) expert * stride_s1 + (s_ne0 != 0 ? i0 * stride_s0 : 0);
#else
    const uint is = (i0 % s_ne0) * stride_s0 + (i1 % s_ne1) * stride_s1 + (i2 % s_ne2) * stride_s2 + (i3 % s_ne3) * stride_s3;
#endif
    const uint id = offset_dst + i3 * stride_dst3 + i2 * stride_dst2 + i1 * stride_dst1 + i0;
    STORE_F32(dst, id, LOAD_F32(dst, id) * LOAD_F32(scale, offset_scale + is));
}
