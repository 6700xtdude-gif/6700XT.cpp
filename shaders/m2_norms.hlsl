// Taylormade M2 — RMSNorm variants (100% shape-agnostic via cbuffer).
// mode 0: Qwen4ExpTextRMSNorm (grouped or ungrouped, (1.0f + W[idx]))
// mode 1: Qwen4ExpTextRMSNormGated (per-head, W[d] WITHOUT +1.0f, * sigmoid(Z[idx]))

StructuredBuffer<float> X     : register(t0);
StructuredBuffer<float> W     : register(t1);
StructuredBuffer<float> Z     : register(t2);
RWStructuredBuffer<float> Out : register(u0);

cbuffer NormParams : register(b0)
{
    uint g_group_size;
    uint g_num_groups;
    uint g_w_stride;  // g_group_size for per-element W, or 0/g_group_size? We use W[gid.x * g_w_stride + d] -> set g_w_stride = g_group_size (mode 0) or 0 (mode 1 shared per head)
    float g_eps;
    uint g_mode;      // 0 = (1+W), 1 = W * sigmoid(Z)
    uint g_pad0;
    uint g_pad1;
    uint g_pad2;
};

groupshared float s_wave_sum[8];

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint g = gid.x;
    if (g >= g_num_groups) return;

    uint tid = gtid.x;
    uint wave_id = tid >> 5u;
    uint lane = tid & 31u;
    uint base = g * g_group_size;

    float sq = 0.0f;
    for (uint d = tid; d < g_group_size; d += 256u) {
        float v = X[base + d];
        sq += v * v;
    }
    float wsum = WaveActiveSum(sq);
    if (lane == 0u) s_wave_sum[wave_id] = wsum;
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float tot = 0.0f;
        [unroll] for (uint w = 0u; w < 8u; ++w) tot += s_wave_sum[w];
        s_wave_sum[0] = rsqrt(tot / float(g_group_size) + g_eps);
    }
    GroupMemoryBarrierWithGroupSync();

    float inv = s_wave_sum[0];
    uint w_base = g * g_w_stride;
    for (uint d2 = tid; d2 < g_group_size; d2 += 256u) {
        uint idx = base + d2;
        float norm_v = X[idx] * inv;
        if (g_mode == 0u) {
            Out[idx] = norm_v * (1.0f + W[w_base + d2]);
        } else {
            float zv = Z[idx];
            float sig = 1.0f / (1.0f + exp(-clamp(zv, -40.0f, 40.0f)));
            Out[idx] = (norm_v * W[w_base + d2]) * sig;
        }
    }
}
