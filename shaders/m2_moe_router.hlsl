// Taylormade M2 — Sparse MoE Router (softmax -> top-k -> norm_topk_prob) + Final Combine.
// mode 0: Router: Logits[num_experts] -> TopIdx[top_k], TopW[top_k]
// mode 1: Combine: Out[d] = SharedOut[d] * sigmoid(SharedGate[0]) + CpuOut[d] + sum_{k=0..g_gpu_k-1} TopW[k] * GpuExpOut[k*H + d]

StructuredBuffer<float> LogitsOrShared : register(t0); // mode0: Logits[E], mode1: SharedOut[H]
StructuredBuffer<float> SharedGate     : register(t1); // mode1: [1]; mode0: optional ExpertMask[E]
StructuredBuffer<float> GpuExpOut      : register(t2); // mode1: [top_k * H]
StructuredBuffer<float> CpuOut         : register(t3); // mode1: [H] (written via ReBAR)
StructuredBuffer<float> TopWIn         : register(t4); // mode1: [top_k]
RWStructuredBuffer<uint>  TopIdxOut    : register(u0); // mode0: [top_k]
RWStructuredBuffer<float> TopWOut      : register(u1); // mode0: [top_k], mode1: FinalOut[H]

cbuffer MoeParams : register(b0)
{
    uint g_mode;
    uint g_E;
    uint g_top_k;
    uint g_norm_topk;
    uint g_H;
    uint g_gpu_k;     // number of GPU-resident top-k slots packed into GpuExpOut[0..g_gpu_k-1]
    uint g_has_cpu;   // 1 if CpuOut is active, 0 otherwise
    uint g_expert_mask; // mode0: 1 if SharedGate holds a 0/1 expert-availability mask
};

#ifndef TM_MOE_MAX_EXPERTS
#define TM_MOE_MAX_EXPERTS 1024
#endif

groupshared float s_probs[TM_MOE_MAX_EXPERTS];

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID)
{
    if (g_mode == 0u) {
        if (gtid.x == 0u) {
            float mx = -1e30f;
            for (uint i = 0u; i < g_E; ++i) mx = max(mx, LogitsOrShared[i]);
            float sum_e = 0.0f;
            for (uint i2 = 0u; i2 < g_E; ++i2) {
                float e = exp(LogitsOrShared[i2] - mx);
                s_probs[i2] = e;
                sum_e += e;
            }
            float inv = 1.0f / sum_e;
            for (uint i3 = 0u; i3 < g_E; ++i3) s_probs[i3] *= inv;

            // Optional availability mask: fixtures that carry a slice of the expert
            // table would otherwise route to experts that do not exist on disk.
            if (g_expert_mask != 0u) {
                float kept = 0.0f;
                for (uint i4a = 0u; i4a < g_E; ++i4a) {
                    s_probs[i4a] *= SharedGate[i4a];
                    kept += s_probs[i4a];
                }
                if (kept > 0.0f) {
                    float invk = 1.0f / kept;
                    for (uint i4b = 0u; i4b < g_E; ++i4b) s_probs[i4b] *= invk;
                }
            }

            float top_sum = 0.0f;
            for (uint k = 0u; k < g_top_k; ++k) {
                float best_p = -1.0f;
                uint best_i = 0u;
                for (uint i4 = 0u; i4 < g_E; ++i4) {
                    if (s_probs[i4] > best_p) { best_p = s_probs[i4]; best_i = i4; }
                }
                TopIdxOut[k] = best_i;
                TopWOut[k] = best_p;
                top_sum += best_p;
                s_probs[best_i] = -2.0f;
            }
            if (g_norm_topk != 0u && top_sum > 0.0f) {
                float inv_top = 1.0f / top_sum;
                for (uint k2 = 0u; k2 < g_top_k; ++k2) TopWOut[k2] *= inv_top;
            }
        }
        return;
    }

    uint d = dtid.x;
    if (d >= g_H) return;
    float sg = SharedGate[0];
    float s_scale = 1.0f / (1.0f + exp(-clamp(sg, -40.0f, 40.0f)));
    float acc = LogitsOrShared[d] * s_scale;
    if (g_has_cpu != 0u) {
        acc += CpuOut[d];
    }
    for (uint k = 0u; k < g_gpu_k; ++k) {
        acc += TopWIn[k] * GpuExpOut[k * g_H + d];
    }
    TopWOut[d] = acc;
}
