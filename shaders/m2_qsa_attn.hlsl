// Taylormade M2 — QSA Indexer + GQA Attention + Partial RoPE + Sigmoid Output Gate.
// mode 0: qsa_prep    — norm+RoPE Q/K, store K/V cache[pos], norm+RoPE idxQ, store idxK_raw[pos]
// mode 1: qsa_indexer — score compressed blocks (compress_ratio), select top_k blocks + tail -> VisMask[pos+1]
// mode 2: qsa_gqa     — 1 workgroup per Q head, sparse GQA attention + sigmoid(gate) -> AttnOut[nq*hd]

StructuredBuffer<float> QGate    : register(t0); // [nq * 2 * hd]
StructuredBuffer<float> KRaw     : register(t1); // [nkv * hd]
StructuredBuffer<float> VRaw     : register(t2); // [nkv * hd]
StructuredBuffer<float> QNormW   : register(t3); // [hd]
StructuredBuffer<float> KNormW   : register(t4); // [hd]
StructuredBuffer<float> IdxQK    : register(t5); // [(inh + 1) * ihd]
StructuredBuffer<float> IdxQNW   : register(t6); // [ihd]
StructuredBuffer<float> IdxKNW   : register(t7); // [ihd]

RWStructuredBuffer<float> QNormed    : register(u0); // [nq * hd]
RWStructuredBuffer<float> GateOut    : register(u1); // [nq * hd]
RWStructuredBuffer<float> KCache     : register(u2); // [max_seq * nkv * hd]
RWStructuredBuffer<float> VCache     : register(u3); // [max_seq * nkv * hd]
RWStructuredBuffer<float> IdxQNormed : register(u4); // [inh * ihd]
RWStructuredBuffer<float> IdxKRawC   : register(u5); // [max_seq * ihd]
RWStructuredBuffer<uint>  VisMask    : register(u6); // [max_seq]
RWStructuredBuffer<float> AttnOut    : register(u7); // [nq * hd]

cbuffer QsaParams : register(b0)
{
    uint  g_mode;
    uint  g_pos;
    uint  g_nq;
    uint  g_nkv;
    uint  g_hd;
    uint  g_rdim;
    float g_theta;
    float g_eps;
    uint  g_inh;
    uint  g_ihd;
    uint  g_budget;
    uint  g_comp;
};

#ifndef TM_QSA_MAX_SEQ
#define TM_QSA_MAX_SEQ 4096
#endif
#ifndef TM_QSA_MAX_HEAD_DIM
#define TM_QSA_MAX_HEAD_DIM 256
#endif
#ifndef TM_QSA_INDEXER_FLOATS
#define TM_QSA_INDEXER_FLOATS 512
#endif
#ifndef TM_QSA_MAX_INDEXER_HEAD_DIM
#define TM_QSA_MAX_INDEXER_HEAD_DIM 128
#endif

groupshared float s_buf[TM_QSA_MAX_HEAD_DIM];
groupshared float s_wave[8];
groupshared float s_iq[TM_QSA_INDEXER_FLOATS];
groupshared float s_scores[TM_QSA_MAX_SEQ];

float FastSigmoid(float v) { return 1.0f / (1.0f + exp(-clamp(v, -40.0f, 40.0f))); }

void ApplyRopeInShared(uint dim, uint pos)
{
    uint half_r = g_rdim >> 1u;
    for (uint i = 0u; i < half_r; ++i) {
        // caller runs single thread or parallel: we'll provide parallel helper inside workgroup
    }
}

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid = gtid.x;
    uint wave_id = tid >> 5u;
    uint lane = tid & 31u;

    if (g_mode == 0u) {
        // gid.x = 0..nq-1 -> Q + Gate[h]
        // gid.x = nq..nq+nkv-1 -> K[kh] + V[kh]
        // gid.x = nq+nkv..nq+nkv+inh-1 -> IdxQ[ih] (and ih==0 copies IdxKRaw)
        if (gid.x < g_nq) {
            uint h = gid.x;
            uint src_off = h * (2u * g_hd);
            float sq = 0.0f;
            for (uint d = tid; d < g_hd; d += 256u) {
                float v = QGate[src_off + d];
                s_buf[d] = v;
                sq += v * v;
                GateOut[h * g_hd + d] = QGate[src_off + g_hd + d];
            }
            float ws = WaveActiveSum(sq);
            if (lane == 0u) s_wave[wave_id] = ws;
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                float tot = 0.0f;
                [unroll] for (uint w = 0u; w < 8u; ++w) tot += s_wave[w];
                s_wave[0] = rsqrt(tot / float(g_hd) + g_eps);
            }
            GroupMemoryBarrierWithGroupSync();
            float inv = s_wave[0];
            for (uint d2 = tid; d2 < g_hd; d2 += 256u) s_buf[d2] *= inv * (1.0f + QNormW[d2]);
            GroupMemoryBarrierWithGroupSync();

            uint half_r = g_rdim >> 1u;
            for (uint d3 = tid; d3 < g_hd; d3 += 256u) {
                float out_v = s_buf[d3];
                if (d3 < g_rdim) {
                    uint pair = (d3 < half_r) ? d3 : (d3 - half_r);
                    float ang = float(g_pos) / pow(g_theta, float(2u * pair) / float(g_rdim));
                    float c = cos(ang), s = sin(ang);
                    float x0 = s_buf[pair], x1 = s_buf[pair + half_r];
                    out_v = (d3 < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                }
                QNormed[h * g_hd + d3] = out_v;
            }
        } else if (gid.x < g_nq + g_nkv) {
            uint kh = gid.x - g_nq;
            uint cache_off = (g_pos * g_nkv + kh) * g_hd;
            float sq = 0.0f;
            for (uint d = tid; d < g_hd; d += 256u) {
                float kv = KRaw[kh * g_hd + d];
                s_buf[d] = kv;
                sq += kv * kv;
                VCache[cache_off + d] = VRaw[kh * g_hd + d];
            }
            float ws = WaveActiveSum(sq);
            if (lane == 0u) s_wave[wave_id] = ws;
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                float tot = 0.0f;
                [unroll] for (uint w = 0u; w < 8u; ++w) tot += s_wave[w];
                s_wave[0] = rsqrt(tot / float(g_hd) + g_eps);
            }
            GroupMemoryBarrierWithGroupSync();
            float inv = s_wave[0];
            for (uint d2 = tid; d2 < g_hd; d2 += 256u) s_buf[d2] *= inv * (1.0f + KNormW[d2]);
            GroupMemoryBarrierWithGroupSync();

            uint half_r = g_rdim >> 1u;
            for (uint d3 = tid; d3 < g_hd; d3 += 256u) {
                float out_v = s_buf[d3];
                if (d3 < g_rdim) {
                    uint pair = (d3 < half_r) ? d3 : (d3 - half_r);
                    float ang = float(g_pos) / pow(g_theta, float(2u * pair) / float(g_rdim));
                    float c = cos(ang), s = sin(ang);
                    float x0 = s_buf[pair], x1 = s_buf[pair + half_r];
                    out_v = (d3 < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                }
                KCache[cache_off + d3] = out_v;
            }
        } else {
            uint ih = gid.x - (g_nq + g_nkv);
            if (ih == 0u) {
                for (uint d = tid; d < g_ihd; d += 256u) {
                    IdxKRawC[g_pos * g_ihd + d] = IdxQK[g_inh * g_ihd + d];
                }
            }
            float sq = 0.0f;
            for (uint d = tid; d < g_ihd; d += 256u) {
                float v = IdxQK[ih * g_ihd + d];
                s_buf[d] = v;
                sq += v * v;
            }
            float ws = WaveActiveSum(sq);
            if (lane == 0u) s_wave[wave_id] = ws;
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u) {
                float tot = 0.0f;
                [unroll] for (uint w = 0u; w < 8u; ++w) tot += s_wave[w];
                s_wave[0] = rsqrt(tot / float(g_ihd) + g_eps);
            }
            GroupMemoryBarrierWithGroupSync();
            float inv = s_wave[0];
            for (uint d2 = tid; d2 < g_ihd; d2 += 256u) s_buf[d2] *= inv * (1.0f + IdxQNW[d2]);
            GroupMemoryBarrierWithGroupSync();

            uint half_r = g_rdim >> 1u;
            for (uint d3 = tid; d3 < g_ihd; d3 += 256u) {
                float out_v = s_buf[d3];
                if (d3 < g_rdim) {
                    uint pair = (d3 < half_r) ? d3 : (d3 - half_r);
                    float ang = float(g_pos) / pow(g_theta, float(2u * pair) / float(g_rdim));
                    float c = cos(ang), s = sin(ang);
                    float x0 = s_buf[pair], x1 = s_buf[pair + half_r];
                    out_v = (d3 < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                }
                IdxQNormed[ih * g_ihd + d3] = out_v;
            }
        }
        return;
    }

    if (g_mode == 1u) {
        // Indexer block scoring & top-K visibility mask.
        // Blocks are independent, so each thread scores one block. The per-block
        // arithmetic is identical to the original serial version (same order), so
        // VisMask is bit-identical; only the thread that computes it changed.
        uint seq_len = g_pos + 1u;
        uint n_blk = seq_len / g_comp;
        uint block_topk = min(g_budget / g_comp, n_blk);

        for (uint t0 = tid; t0 < seq_len; t0 += 256u) VisMask[t0] = 0u;
        for (uint i = tid; i < g_inh * g_ihd; i += 256u) s_iq[i] = IdxQNormed[i];
        GroupMemoryBarrierWithGroupSync();

        const float inv_sqrt_d = rsqrt(float(g_ihd));
        const uint half_r = g_rdim >> 1u;
        for (uint b = tid; b < n_blk; b += 256u) {
            float bk_raw[TM_QSA_MAX_INDEXER_HEAD_DIM];
            float sq = 0.0f;
            for (uint d = 0u; d < g_ihd; ++d) {
                float acc = 0.0f;
                for (uint j = 0u; j < g_comp; ++j) acc += IdxKRawC[(b * g_comp + j) * g_ihd + d];
                float avg = acc / float(g_comp);
                bk_raw[d] = avg;
                sq += avg * avg;
            }
            float inv = rsqrt(sq / float(g_ihd) + g_eps);
            float bk[TM_QSA_MAX_INDEXER_HEAD_DIM];
            for (uint d2 = 0u; d2 < g_ihd; ++d2) bk_raw[d2] *= inv * (1.0f + IdxKNW[d2]);
            uint b_pos = b * g_comp;
            for (uint d3 = 0u; d3 < g_ihd; ++d3) {
                if (d3 < g_rdim) {
                    uint pair = (d3 < half_r) ? d3 : (d3 - half_r);
                    float ang = float(b_pos) / pow(g_theta, float(2u * pair) / float(g_rdim));
                    float c = cos(ang), s = sin(ang);
                    float x0 = bk_raw[pair], x1 = bk_raw[pair + half_r];
                    bk[d3] = (d3 < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                } else {
                    bk[d3] = bk_raw[d3];
                }
            }
            float sc = 0.0f;
            for (uint ih = 0u; ih < g_inh; ++ih) {
                float dotv = 0.0f;
                for (uint d4 = 0u; d4 < g_ihd; ++d4) dotv += s_iq[ih * g_ihd + d4] * bk[d4];
                sc += max(0.0f, dotv);
            }
            s_scores[b] = sc * inv_sqrt_d;
        }
        GroupMemoryBarrierWithGroupSync();

        if (tid == 0u) {
            // Select top block_topk blocks (preserving tie order: lower index first)
            for (uint k = 0u; k < block_topk; ++k) {
                float best_s = -1e30f;
                uint best_b = 0u;
                for (uint b2 = 0u; b2 < n_blk; ++b2) {
                    if (s_scores[b2] > best_s) { best_s = s_scores[b2]; best_b = b2; }
                }
                s_scores[best_b] = -1e31f;
                for (uint j2 = 0u; j2 < g_comp; ++j2) VisMask[best_b * g_comp + j2] = 1u;
            }
            for (uint t_tail = n_blk * g_comp; t_tail < seq_len; ++t_tail) {
                VisMask[t_tail] = 1u;
            }
        }
        return;
    }

    // mode 2: GQA attention per Q head (gid.x = h)
    uint h = gid.x;
    if (h >= g_nq) return;
    uint kh = h / (g_nq / g_nkv);
    uint seq_len = g_pos + 1u;
    float scale = rsqrt(float(g_hd));

    for (uint d = tid; d < g_hd; d += 256u) s_buf[d] = QNormed[h * g_hd + d];
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float mx = -1e30f;
        for (uint tok = 0u; tok < seq_len; ++tok) {
            if (VisMask[tok] == 0u) {
                s_scores[tok] = -1e30f;
                continue;
            }
            uint koff = (tok * g_nkv + kh) * g_hd;
            float dotv = 0.0f;
            for (uint d2 = 0u; d2 < g_hd; ++d2) dotv += s_buf[d2] * KCache[koff + d2];
            float sc = dotv * scale;
            s_scores[tok] = sc;
            mx = max(mx, sc);
        }
        float sum_e = 0.0f;
        for (uint tok2 = 0u; tok2 < seq_len; ++tok2) {
            if (VisMask[tok2] != 0u) {
                float e = exp(s_scores[tok2] - mx);
                s_scores[tok2] = e;
                sum_e += e;
            } else {
                s_scores[tok2] = 0.0f;
            }
        }
        s_wave[0] = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float inv_sum = s_wave[0];
    for (uint d3 = tid; d3 < g_hd; d3 += 256u) {
        float acc = 0.0f;
        for (uint tok3 = 0u; tok3 < seq_len; ++tok3) {
            float w = s_scores[tok3] * inv_sum;
            if (w > 0.0f) {
                acc += w * VCache[(tok3 * g_nkv + kh) * g_hd + d3];
            }
        }
        float g = GateOut[h * g_hd + d3];
        AttnOut[h * g_hd + d3] = acc * FastSigmoid(g);
    }
}
