// Taylormade M2 — Arbitrary-N, Arbitrary-K Wave32 Q8_G32 GEMV (conflict-free 33-stride LDS, K_TILE=2048).
// Spec: SPEC-002 Invariant I1 & I9 (zero model constants, <=9 KiB LDS).

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Scales  : register(t1);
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

float UnpackS8Dot(uint packed4, uint lb_base, uint offset_in_blk)
{
    float s = 0.0f;
    [unroll] for (uint j = 0u; j < 4u; ++j) {
        int q = asint(packed4 << (24u - j * 8u)) >> 24;
        s += float(q) * s_x[lb_base + offset_in_blk + j];
    }
    return s;
}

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
                uint b0 = r0 + b, b1 = r1 + b, b2 = r2 + b, b3 = r3 + b;

                uint4 q0a = Weights.Load4(b0 * 32u);
                uint4 q0b = Weights.Load4(b0 * 32u + 16u);
                uint4 q1a = Weights.Load4(b1 * 32u);
                uint4 q1b = Weights.Load4(b1 * 32u + 16u);
                uint4 q2a = Weights.Load4(b2 * 32u);
                uint4 q2b = Weights.Load4(b2 * 32u + 16u);
                uint4 q3a = Weights.Load4(b3 * 32u);
                uint4 q3b = Weights.Load4(b3 * 32u + 16u);

                uint sp0 = Scales.Load((b0 >> 1u) * 4u);
                uint sp1 = Scales.Load((b1 >> 1u) * 4u);
                uint sp2 = Scales.Load((b2 >> 1u) * 4u);
                uint sp3 = Scales.Load((b3 >> 1u) * 4u);

                float sc0 = f16tof32((b0 & 1u) ? (sp0 >> 16u) : (sp0 & 0xFFFFu));
                float sc1 = f16tof32((b1 & 1u) ? (sp1 >> 16u) : (sp1 & 0xFFFFu));
                float sc2 = f16tof32((b2 & 1u) ? (sp2 >> 16u) : (sp2 & 0xFFFFu));
                float sc3 = f16tof32((b3 & 1u) ? (sp3 >> 16u) : (sp3 & 0xFFFFu));

                uint lds_base = lb * 33u;
                float bs0 = UnpackS8Dot(q0a.x, lds_base, 0u)  + UnpackS8Dot(q0a.y, lds_base, 4u)
                          + UnpackS8Dot(q0a.z, lds_base, 8u)  + UnpackS8Dot(q0a.w, lds_base, 12u)
                          + UnpackS8Dot(q0b.x, lds_base, 16u) + UnpackS8Dot(q0b.y, lds_base, 20u)
                          + UnpackS8Dot(q0b.z, lds_base, 24u) + UnpackS8Dot(q0b.w, lds_base, 28u);
                float bs1 = UnpackS8Dot(q1a.x, lds_base, 0u)  + UnpackS8Dot(q1a.y, lds_base, 4u)
                          + UnpackS8Dot(q1a.z, lds_base, 8u)  + UnpackS8Dot(q1a.w, lds_base, 12u)
                          + UnpackS8Dot(q1b.x, lds_base, 16u) + UnpackS8Dot(q1b.y, lds_base, 20u)
                          + UnpackS8Dot(q1b.z, lds_base, 24u) + UnpackS8Dot(q1b.w, lds_base, 28u);
                float bs2 = UnpackS8Dot(q2a.x, lds_base, 0u)  + UnpackS8Dot(q2a.y, lds_base, 4u)
                          + UnpackS8Dot(q2a.z, lds_base, 8u)  + UnpackS8Dot(q2a.w, lds_base, 12u)
                          + UnpackS8Dot(q2b.x, lds_base, 16u) + UnpackS8Dot(q2b.y, lds_base, 20u)
                          + UnpackS8Dot(q2b.z, lds_base, 24u) + UnpackS8Dot(q2b.w, lds_base, 28u);
                float bs3 = UnpackS8Dot(q3a.x, lds_base, 0u)  + UnpackS8Dot(q3a.y, lds_base, 4u)
                          + UnpackS8Dot(q3a.z, lds_base, 8u)  + UnpackS8Dot(q3a.w, lds_base, 12u)
                          + UnpackS8Dot(q3b.x, lds_base, 16u) + UnpackS8Dot(q3b.y, lds_base, 20u)
                          + UnpackS8Dot(q3b.z, lds_base, 24u) + UnpackS8Dot(q3b.w, lds_base, 28u);

                acc0 += sc0 * bs0;
                acc1 += sc1 * bs1;
                acc2 += sc2 * bs2;
                acc3 += sc3 * bs3;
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
