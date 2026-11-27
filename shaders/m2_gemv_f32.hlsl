// Taylormade M2 — Arbitrary-N, Arbitrary-K Wave32 FP32 GEMV (conflict-free 33-stride LDS).
// Spec: SPEC-002 Invariant I1 & I9 (zero model constants, <=9 KiB LDS).

ByteAddressBuffer Weights : register(t0);
StructuredBuffer<float> X : register(t2);
RWStructuredBuffer<float> Y : register(u0);

cbuffer GemvParams : register(b0)
{
    uint g_N;
    uint g_K;
    uint g_G;      // g_K / 32
    uint g_unused;
};

groupshared float s_x[64 * 33];

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid      = gtid.x;
    uint wave_id  = tid >> 5u;
    uint lane     = tid & 31u;
    uint row_base = gid.x * 32u + wave_id * 4u;

    uint r0 = min(row_base + 0u, g_N - 1u) * g_G;
    uint r1 = min(row_base + 1u, g_N - 1u) * g_G;
    uint r2 = min(row_base + 2u, g_N - 1u) * g_G;
    uint r3 = min(row_base + 3u, g_N - 1u) * g_G;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint blk_start = 0u; blk_start < g_G; blk_start += 64u) {
        uint blk_count = min(64u, g_G - blk_start);
        for (uint lb = wave_id; lb < blk_count; lb += 8u) {
            s_x[lb * 33u + lane] = X[(blk_start + lb) * 32u + lane];
        }
        GroupMemoryBarrierWithGroupSync();

        if (row_base < g_N) {
            for (uint lb = lane; lb < blk_count; lb += 32u) {
                uint b = blk_start + lb;
                uint off0 = (r0 + b) * 128u;
                uint off1 = (r1 + b) * 128u;
                uint off2 = (r2 + b) * 128u;
                uint off3 = (r3 + b) * 128u;
                uint lds_base = lb * 33u;

                [unroll] for (uint j = 0u; j < 32u; j += 4u) {
                    float4 xv = float4(
                        s_x[lds_base + j + 0u],
                        s_x[lds_base + j + 1u],
                        s_x[lds_base + j + 2u],
                        s_x[lds_base + j + 3u]);
                    acc0 += dot(asfloat(Weights.Load4(off0 + j * 4u)), xv);
                    acc1 += dot(asfloat(Weights.Load4(off1 + j * 4u)), xv);
                    acc2 += dot(asfloat(Weights.Load4(off2 + j * 4u)), xv);
                    acc3 += dot(asfloat(Weights.Load4(off3 + j * 4u)), xv);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float s0 = WaveActiveSum(acc0);
    float s1 = WaveActiveSum(acc1);
    float s2 = WaveActiveSum(acc2);
    float s3 = WaveActiveSum(acc3);
    if (lane == 0u) {
        if (row_base + 0u < g_N) Y[row_base + 0u] = s0;
        if (row_base + 1u < g_N) Y[row_base + 1u] = s1;
        if (row_base + 2u < g_N) Y[row_base + 2u] = s2;
        if (row_base + 3u < g_N) Y[row_base + 3u] = s3;
    }
}
