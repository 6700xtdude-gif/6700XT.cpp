// Taylormade M2 — Gated DeltaNet single-token conv1d + recurrent state step.
// mode 0: causal depthwise conv1d update (conv_kernel = g_conv_k, typically 4)
// mode 1: Gated DeltaNet recurrence per v_head (1 workgroup of 128 threads = 4 Wave32s per v_head)

StructuredBuffer<float> InA    : register(t0); // mode0: QKV[conv_dim], mode1: ConvOut[conv_dim]
StructuredBuffer<float> InB    : register(t1); // mode0: ConvW[conv_dim * conv_k], mode1: B[nv]
StructuredBuffer<float> InC    : register(t2); // mode1: A[nv]
StructuredBuffer<float> InD    : register(t3); // mode1: A_log[nv]
StructuredBuffer<float> InE    : register(t4); // mode1: dt_bias[nv]
RWStructuredBuffer<float> State : register(u0); // mode0: ConvState[(conv_k-1)*conv_dim], mode1: S[nv, dk, dv]
RWStructuredBuffer<float> Out   : register(u1); // mode0: ConvOut[conv_dim], mode1: AttnOut[nv * dv]

cbuffer GdnParams : register(b0)
{
    uint g_mode;
    uint g_conv_dim;
    uint g_conv_k;
    uint g_nk;
    uint g_nv;
    uint g_dk;
    uint g_dv;
    float g_eps;
};

groupshared float s_q[256];
groupshared float s_k[256];
groupshared float s_wave[4];
groupshared float s_beta;
groupshared float s_decay;

float FastSigmoid(float v) { return 1.0f / (1.0f + exp(-clamp(v, -40.0f, 40.0f))); }

[WaveSize(32)]
[numthreads(128, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{
    if (g_mode == 0u) {
        uint c = dtid.x;
        if (c >= g_conv_dim) return;

        uint k = g_conv_k;
        float acc = 0.0f;
        uint w_base = c * k;
        for (uint j = 0u; j + 1u < k; ++j) {
            float sj = State[j * g_conv_dim + c];
            acc += InB[w_base + j] * sj;
        }
        float x_cur = InA[c];
        acc += InB[w_base + (k - 1u)] * x_cur;

        for (uint j2 = 0u; j2 + 2u < k; ++j2) {
            State[j2 * g_conv_dim + c] = State[(j2 + 1u) * g_conv_dim + c];
        }
        if (k >= 2u) {
            State[(k - 2u) * g_conv_dim + c] = x_cur;
        }
        Out[c] = acc / (1.0f + exp(-clamp(acc, -40.0f, 40.0f)));
        return;
    }

    uint h = gid.x;
    if (h >= g_nv) return;
    uint tid = gtid.x;
    uint wave_id = tid >> 5u;
    uint lane = tid & 31u;

    uint gva_ratio = g_nv / g_nk;
    uint hk = h / gva_ratio;
    uint q_off = hk * g_dk;
    uint k_off = g_nk * g_dk + hk * g_dk;
    uint v_off = 2u * g_nk * g_dk + h * g_dv;

    float q_sq = 0.0f, k_sq = 0.0f;
    for (uint ik = tid; ik < g_dk; ik += 128u) {
        float qv = InA[q_off + ik];
        float kv = InA[k_off + ik];
        s_q[ik] = qv;
        s_k[ik] = kv;
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    float wq = WaveActiveSum(q_sq);
    float wk = WaveActiveSum(k_sq);
    if (lane == 0u) {
        s_wave[wave_id] = wq;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float tq = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
        s_wave[0] = rsqrt(tq + g_eps) * rsqrt(float(g_dk));
    }
    GroupMemoryBarrierWithGroupSync();
    float q_scale = s_wave[0];

    if (lane == 0u) {
        s_wave[wave_id] = wk;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0u) {
        float tk = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
        s_wave[0] = rsqrt(tk + g_eps);
        s_beta = FastSigmoid(InB[h]);
        float sp_in = InC[h] + InE[h];
        float sp = (sp_in > 20.0f) ? sp_in : log(1.0f + exp(sp_in));
        s_decay = exp(-exp(InD[h]) * sp);
    }
    GroupMemoryBarrierWithGroupSync();
    float k_scale = s_wave[0];

    for (uint ik2 = tid; ik2 < g_dk; ik2 += 128u) {
        s_q[ik2] *= q_scale;
        s_k[ik2] *= k_scale;
    }
    GroupMemoryBarrierWithGroupSync();

    float beta = s_beta;
    float decay = s_decay;
    uint s_base = h * g_dk * g_dv;

    for (uint iv = tid; iv < g_dv; iv += 128u) {
        float kv_mem = 0.0f;
        for (uint ik3 = 0u; ik3 < g_dk; ++ik3) {
            float sv = State[s_base + ik3 * g_dv + iv] * decay;
            kv_mem += sv * s_k[ik3];
        }
        float v_t = InA[v_off + iv];
        float delta = (v_t - kv_mem) * beta;
        float out_v = 0.0f;
        for (uint ik4 = 0u; ik4 < g_dk; ++ik4) {
            uint idx = s_base + ik4 * g_dv + iv;
            float s_new = State[idx] * decay + s_k[ik4] * delta;
            State[idx] = s_new;
            out_v += s_new * s_q[ik4];
        }
        Out[h * g_dv + iv] = out_v;
    }
}
