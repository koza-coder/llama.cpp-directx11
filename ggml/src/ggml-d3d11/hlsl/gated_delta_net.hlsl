#include "common.hlsli"

// GATED_DELTA_NET (f32), following the CPU reference. Every state row j of every (sequence, head) evolves on its
// own; LANES threads (LANES=1: one) share a row: for each token t in t0..t1-1
//   row *= exp(g)  (scalar g, or per element for KDA)
//   delta = (v[j] - dot(row, k)) * beta;  row += delta * k;  out[t, j] = dot(row, q) * scale
// dst holds the attention output [S_v * H * n_tokens * n_seqs] followed by K state snapshots
// [S_v * S_v * H * n_seqs each]. With K == 1 a dispatch may cover a token range: the state continues from the
// dst state area when t0 > 0. defines: S_V (multiple of 4), KDA
// The states go to st (slot s at offset_st + s * st_slot_stride): the dst state area, or the recurrent cache
// when the CPY that follows is fused (STATE_OUT: st is bound to the cache view; otherwise st is dst)

#define q_buf  UAV_SLOT(0)
#define k_buf  UAV_SLOT(1)
#define v_buf  UAV_SLOT(2)
#define g_buf  UAV_SLOT(3)
#define b_buf  UAV_SLOT(4)
#define s_buf  UAV_SLOT(5)
#define dst    UAV_SLOT(6)
#if defined(STATE_OUT)
#define st     UAV_SLOT(7)
#else
#define st dst
#endif

// REPLAY (exp1623): the first n_rep[seq] of n_pend pending words (pk, pv, pgb: gates, then betas) run before the new ones, without an
// output; with keep the state output is the state after them. Not together with STATE_OUT
#if defined(REPLAY)
#define pk_buf   UAV_SLOT(7)
#define pv_buf   UAV_SLOT(8)
#define pgb_buf  UAV_SLOT(9)
#define nrep_buf UAV_SLOT(10)
#endif

cbuffer Params : register(b0) {
    uint offset_q;
    uint offset_k;
    uint offset_v;
    uint offset_g;
    uint offset_b;
    uint offset_s;
    uint offset_dst;

    uint stride_q1;
    uint stride_q2;
    uint stride_q3;
    uint stride_k1;
    uint stride_k2;
    uint stride_k3;
    uint stride_v1;
    uint stride_v2;
    uint stride_v3;
    uint stride_g1;
    uint stride_g2;
    uint stride_g3;
    uint stride_b1;
    uint stride_b2;
    uint stride_b3;

    uint n_head;
    uint n_tokens;
    uint neq1;
    uint nek1;
    uint rq3;
    uint rk3;
    uint state_seq_stride;   // src_state->nb[3] in elements
    uint n_snap;             // K
    uint t0;
    uint t1;
    uint n_rows;             // n_seqs * n_head * S_V
    float scale;
    uint offset_st;
    uint st_slot_stride;
#if defined(REPLAY)
    uint offset_pk;
    uint offset_pv;
    uint offset_pgb;
    uint offset_nrep;
    uint stride_pk1;
    uint stride_pk2;
    uint stride_pk3;
    uint stride_pv1;
    uint stride_pv2;
    uint stride_pv3;
    uint stride_pg1;
    uint stride_pg2;
    uint stride_pg3;
    uint n_pend;
    uint keep;
#endif

    uint nwg_x;
};

// variants listed without LANES (old shaders.txt prewarm lists) are the one-thread-per-row case
#ifndef LANES
#define LANES 1
#endif
// LANES threads share one state row (S_V % (4 * LANES) == 0): lane l holds the float4 columns l, l + LANES, ...
// The two dot products per token are summed through groupshared memory; red_k and red_q alternate, so two
// barriers per token suffice (a buffer is rewritten only after the other one's barrier). Threads past n_rows
// keep running (no early return before a barrier) and skip their loads and stores.
#define NV (S_V / (4 * LANES))
groupshared float red_k[WG_SIZE];
groupshared float red_q[WG_SIZE];

[numthreads(WG_SIZE, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 lid : SV_GroupThreadID) {
    const uint gt   = flat_index(id, nwg_x);
    const uint lane = lid.x % LANES;
    const uint c0   = lid.x - lane;   // first slot of this row's lanes
    const uint r    = gt / LANES;
    const bool live = r < n_rows;
    const uint rr   = live ? r : 0;
    const uint iv3 = rr / (n_head * S_V);
    const uint iv1 = (rr / S_V) % n_head;
    const uint j   = rr % S_V;
    const uint iq1 = iv1 % neq1;
    const uint ik1 = iv1 % nek1;
    const uint iq3 = iv3 / rq3;
    const uint ik3 = iv3 / rk3;

    const uint state_row = (iv3 * n_head + iv1) * S_V * S_V + j * S_V;

    float4 row[NV];
    for (uint a = 0; a < NV; a++) {
        const uint c = 4 * (lane + LANES * a);
        row[a] = 0.0f;
        if (live) {
            row[a] = t0 == 0 ? asfloat(s_buf.Load4((offset_s + iv3 * state_seq_stride + iv1 * S_V * S_V + j * S_V + c) * 4))
                             : asfloat(st.Load4((offset_st + state_row + c) * 4));
        }
    }

#if defined(REPLAY)
    if (t0 == 0) {
        // every group runs n_pend steps: FXC wants the same number of barriers for all threads, whatever the buffer holds
        const uint n_row = min(nrep_buf.Load((offset_nrep + iv3) * 4), n_pend);
        [loop] for (uint tp = 0; tp < n_pend; tp++) {
            const uint  pk_base = offset_pk + iv3 * stride_pk3 + tp * stride_pk2 + ik1 * stride_pk1;
            const uint  pg_base = offset_pgb + iv3 * stride_pg3 + iv1 * stride_pg1;
            const float pv      = LOAD_F32(pv_buf, offset_pv + iv3 * stride_pv3 + tp * stride_pv2 + iv1 * stride_pv1 + j);
            const float pbeta   = LOAD_F32(pgb_buf, pg_base + (n_pend + tp) * stride_pg2);
            const bool  run     = tp < n_row;
            float4 next[NV], pkk[NV];
            float  psum = 0.0f;
            for (uint p0 = 0; p0 < NV; p0++) {
                const uint c = 4 * (lane + LANES * p0);
#if defined(KDA)
                next[p0] = row[p0] * exp(asfloat(pgb_buf.Load4((pg_base + tp * stride_pg2 + c) * 4)));
#else
                next[p0] = row[p0] * exp(LOAD_F32(pgb_buf, pg_base + tp * stride_pg2));
#endif
                pkk[p0] = asfloat(pk_buf.Load4((pk_base + c) * 4));
                psum += dot(next[p0], pkk[p0]);
            }
            // red_q and red_k in turn, red_q for the last step: the loop over the new words starts with red_k
            const bool use_q = ((n_pend - tp) & 1u) != 0u;
            if (use_q) {
                red_q[lid.x] = psum;
            } else {
                red_k[lid.x] = psum;
            }
            GroupMemoryBarrierWithGroupSync();
            float ptot = 0.0f;
            for (uint pl = 0; pl < LANES; pl++) {
                ptot += use_q ? red_q[c0 + pl] : red_k[c0 + pl];
            }
            for (uint p1 = 0; p1 < NV; p1++) {
                row[p1] = run ? next[p1] + (pv - ptot) * pbeta * pkk[p1] : row[p1];
            }
        }
        if (live && keep != 0) {
            for (uint p2 = 0; p2 < NV; p2++) {
                st.Store4((offset_st + state_row + 4 * (lane + LANES * p2)) * 4, asuint(row[p2]));
            }
        }
    }
#endif

    for (uint t = t0; t < t1; t++) {
        const uint q_base = offset_q + iq3 * stride_q3 + t * stride_q2 + iq1 * stride_q1;
        const uint k_base = offset_k + ik3 * stride_k3 + t * stride_k2 + ik1 * stride_k1;
        const uint g_base = offset_g + iv3 * stride_g3 + t * stride_g2 + iv1 * stride_g1;
        const float v    = LOAD_F32(v_buf, offset_v + iv3 * stride_v3 + t * stride_v2 + iv1 * stride_v1 + j);
        const float beta = LOAD_F32(b_buf, offset_b + iv3 * stride_b3 + t * stride_b2 + iv1 * stride_b1);
#if !defined(KDA)
        const float decay = exp(LOAD_F32(g_buf, g_base));
#endif
        float4 kk[NV];
        float sum = 0.0f;
        for (uint a3 = 0; a3 < NV; a3++) {
            const uint c = 4 * (lane + LANES * a3);
#if defined(KDA)
            row[a3] *= exp(asfloat(g_buf.Load4((g_base + c) * 4)));
#else
            row[a3] *= decay;
#endif
            kk[a3] = asfloat(k_buf.Load4((k_base + c) * 4));
            sum += dot(row[a3], kk[a3]);
        }
        red_k[lid.x] = sum;
        GroupMemoryBarrierWithGroupSync();
        float tot = 0.0f;
        for (uint l = 0; l < LANES; l++) {
            tot += red_k[c0 + l];
        }
        const float delta = (v - tot) * beta;
        float out_v = 0.0f;
        for (uint a5 = 0; a5 < NV; a5++) {
            row[a5] += delta * kk[a5];
            out_v += dot(row[a5], asfloat(q_buf.Load4((q_base + 4 * (lane + LANES * a5)) * 4)));
        }
        red_q[lid.x] = out_v;
        GroupMemoryBarrierWithGroupSync();
        if (live && lane == 0) {
            float oq = 0.0f;
            for (uint l2 = 0; l2 < LANES; l2++) {
                oq += red_q[c0 + l2];
            }
            STORE_F32(dst, offset_dst + (iv3 * n_tokens * n_head + t * n_head + iv1) * S_V + j, oq * scale);
        }

        if (live && n_snap > 1) {
            const int slot = (int) n_tokens - 1 - (int) t;
            if (slot >= 0 && slot < (int) n_snap) {
                const uint o = offset_st + (uint) slot * st_slot_stride + state_row;
                for (uint a6 = 0; a6 < NV; a6++) {
                    st.Store4((o + 4 * (lane + LANES * a6)) * 4, asuint(row[a6]));
                }
            }
        }
    }

#if defined(REPLAY)
    if (live && keep == 0) {
#else
    if (live && n_snap == 1) {
#endif
        for (uint a7 = 0; a7 < NV; a7++) {
            st.Store4((offset_st + state_row + 4 * (lane + LANES * a7)) * 4, asuint(row[a7]));
        }
    }
}
