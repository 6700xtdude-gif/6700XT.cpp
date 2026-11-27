// Taylormade M3.4 - Q8_G32 two-row GEMM for MTP verification (k = 2).
//
// Same conflict-free 33-stride LDS layout as m2_gemv_q8, but each weight block is
// multiplied by two activation rows while it is in registers. That halves weight
// traffic per token, which is the whole point of verifying a draft pair in one pass.
// LDS: 2 * 64 * 33 floats = 16.9 KiB (< 24 KiB per invariant I9).
// Spec: SPEC-002 Invariant I1 (zero model constants) & I9 (LDS / Wave32 discipline).

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Scales  : register(t1);
StructuredBuffer<float> X : register(t2);   // [2 * K], row-major
RWStructuredBuffer<float> Y : register(u0); // [2 * N], row-major

cbuffer GemvParams : register(b0)
{
    uint g_N;
    uint g_K;
    uint g_G;      // g_K / 32
    uint g_unused;
};

#define LDS_ROWS   64u
#define LDS_STRIDE 33u
#define LDS_PLANE  (LDS_ROWS * LDS_STRIDE)

groupshared float s_x[2u * LDS_ROWS * LDS_STRIDE];

void Acc2(uint packed4, uint lb_base, uint off, inout float a, inout float b)
{
    [unroll] for (uint j = 0u; j < 4u; ++j) {
        int q = asint(packed4 << (24u - j * 8u)) >> 24;
        float qf = float(q);
        a += qf * s_x[lb_base + off + j];
        b += qf * s_x[LDS_PLANE + lb_base + off + j];
    }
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

    float a0m0 = 0.0f, a0m1 = 0.0f;
    float a1m0 = 0.0f, a1m1 = 0.0f;
    float a2m0 = 0.0f, a2m1 = 0.0f;
    float a3m0 = 0.0f, a3m1 = 0.0f;

    for (uint blk_start = 0u; blk_start < g_G; blk_start += LDS_ROWS) {
        uint blk_count = min(LDS_ROWS, g_G - blk_start);
        for (uint lb = wave_id; lb < blk_count; lb += 8u) {
            uint col = (blk_start + lb) * 32u + lane;
            s_x[lb * LDS_STRIDE + lane]          = X[col];
            s_x[LDS_PLANE + lb * LDS_STRIDE + lane] = X[g_K + col];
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

                uint lds_base = lb * LDS_STRIDE;
                float bs0 = 0.0f, bt0 = 0.0f;
                float bs1 = 0.0f, bt1 = 0.0f;
                float bs2 = 0.0f, bt2 = 0.0f;
                float bs3 = 0.0f, bt3 = 0.0f;

                Acc2(q0a.x, lds_base, 0u,  bs0, bt0); Acc2(q0a.y, lds_base, 4u,  bs0, bt0);
                Acc2(q0a.z, lds_base, 8u,  bs0, bt0); Acc2(q0a.w, lds_base, 12u, bs0, bt0);
                Acc2(q0b.x, lds_base, 16u, bs0, bt0); Acc2(q0b.y, lds_base, 20u, bs0, bt0);
                Acc2(q0b.z, lds_base, 24u, bs0, bt0); Acc2(q0b.w, lds_base, 28u, bs0, bt0);

                Acc2(q1a.x, lds_base, 0u,  bs1, bt1); Acc2(q1a.y, lds_base, 4u,  bs1, bt1);
                Acc2(q1a.z, lds_base, 8u,  bs1, bt1); Acc2(q1a.w, lds_base, 12u, bs1, bt1);
                Acc2(q1b.x, lds_base, 16u, bs1, bt1); Acc2(q1b.y, lds_base, 20u, bs1, bt1);
                Acc2(q1b.z, lds_base, 24u, bs1, bt1); Acc2(q1b.w, lds_base, 28u, bs1, bt1);

                Acc2(q2a.x, lds_base, 0u,  bs2, bt2); Acc2(q2a.y, lds_base, 4u,  bs2, bt2);
                Acc2(q2a.z, lds_base, 8u,  bs2, bt2); Acc2(q2a.w, lds_base, 12u, bs2, bt2);
                Acc2(q2b.x, lds_base, 16u, bs2, bt2); Acc2(q2b.y, lds_base, 20u, bs2, bt2);
                Acc2(q2b.z, lds_base, 24u, bs2, bt2); Acc2(q2b.w, lds_base, 28u, bs2, bt2);

                Acc2(q3a.x, lds_base, 0u,  bs3, bt3); Acc2(q3a.y, lds_base, 4u,  bs3, bt3);
                Acc2(q3a.z, lds_base, 8u,  bs3, bt3); Acc2(q3a.w, lds_base, 12u, bs3, bt3);
                Acc2(q3b.x, lds_base, 16u, bs3, bt3); Acc2(q3b.y, lds_base, 20u, bs3, bt3);
                Acc2(q3b.z, lds_base, 24u, bs3, bt3); Acc2(q3b.w, lds_base, 28u, bs3, bt3);

                a0m0 += sc0 * bs0; a0m1 += sc0 * bt0;
                a1m0 += sc1 * bs1; a1m1 += sc1 * bt1;
                a2m0 += sc2 * bs2; a2m1 += sc2 * bt2;
                a3m0 += sc3 * bs3; a3m1 += sc3 * bt3;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float s0m0 = WaveActiveSum(a0m0), s0m1 = WaveActiveSum(a0m1);
    float s1m0 = WaveActiveSum(a1m0), s1m1 = WaveActiveSum(a1m1);
    float s2m0 = WaveActiveSum(a2m0), s2m1 = WaveActiveSum(a2m1);
    float s3m0 = WaveActiveSum(a3m0), s3m1 = WaveActiveSum(a3m1);

    if (lane == 0u) {
        if (row_base + 0u < g_N) { Y[row_base + 0u] = s0m0; Y[g_N + row_base + 0u] = s0m1; }
        if (row_base + 1u < g_N) { Y[row_base + 1u] = s1m0; Y[g_N + row_base + 1u] = s1m1; }
        if (row_base + 2u < g_N) { Y[row_base + 2u] = s2m0; Y[g_N + row_base + 2u] = s2m1; }
        if (row_base + 3u < g_N) { Y[row_base + 3u] = s3m0; Y[g_N + row_base + 3u] = s3m1; }
    }
}
