#include "common.hlsli"

// exp1564: dst = act(a [+ c]) * b in one dispatch, f32; defines: SILU, SIGMOID or SOFTPLUS, HAS_ADD
// b and c are broadcast over a; dst is contiguous. Same formulas as unary.hlsl

#define src_a UAV_SLOT(0)
#define src_b UAV_SLOT(1)
#define src_c UAV_SLOT(2)
#define dst   UAV_SLOT(3)

cbuffer Params : register(b0) {
    uint ne, offset_dst, ne0, ne1, ne2;
    uint offset_a, a_s0, a_s1, a_s2, a_s3;
    uint offset_b, b_s0, b_s1, b_s2, b_s3, b_ne0, b_ne1, b_ne2, b_ne3;
    uint offset_c, c_s0, c_s1, c_s2, c_s3, c_ne0, c_ne1, c_ne2, c_ne3;
    uint nwg_x;
};

float act(float x) {
#if defined(SIGMOID)
    return 1.0f / (1.0f + exp(-x));
#elif defined(SILU)
    return x / (1.0f + exp(-x));
#elif defined(SOFTPLUS)
    if (x > 20.0f) {
        return x;
    }
    const float e  = exp(x);          // log(1 + e), see ggml_log1p in unary.hlsl; e is never below 0
    const float y  = e / (2.0f + e);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float r = e <= 1.0f ? 2.0f * y * p : log(1.0f + e);
    return e < 2.5e-38f ? e : r;
#endif
}

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    const uint idx = flat_index(gid, nwg_x);
    if (idx >= ne) {
        return;
    }
    const uint i0 = idx % ne0;
    const uint r1 = idx / ne0, i1 = r1 % ne1;
    const uint r2 = r1 / ne1,  i2 = r2 % ne2;
    const uint i3 = r2 / ne2;
    float a = LOAD_F32(src_a, offset_a + i0 * a_s0 + i1 * a_s1 + i2 * a_s2 + i3 * a_s3);
#if defined(HAS_ADD)
    a += LOAD_F32(src_c, offset_c + (i0 % c_ne0) * c_s0 + (i1 % c_ne1) * c_s1 + (i2 % c_ne2) * c_s2 + (i3 % c_ne3) * c_s3);
#endif
    const float b = LOAD_F32(src_b, offset_b + (i0 % b_ne0) * b_s0 + (i1 % b_ne1) * b_s1 + (i2 % b_ne2) * b_s2 + (i3 % b_ne3) * b_s3);
    STORE_F32(dst, offset_dst + idx, act(a) * b);
}
