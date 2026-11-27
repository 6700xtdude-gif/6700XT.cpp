// Taylormade M3.4b - Q8_G32 two-row GEMM, vectorised LDS (v2).
//
// v1 read x one float at a time, so a lane owning a 32-weight block issued 32
// scalar LDS loads per row (and the kernel measured LDS-bound at ~143 GB/s).
// v2 pads the stride to 36 floats (16 B aligned) and loads x as float4, so the
// same 128 B per row arrives in 8 transactions instead of 32.
//
// LDS: 2 * 64 * 36 floats = 18.4 KiB (< 24 KiB, invariant I9).
// Spec: SPEC-002 Invariant I1 (zero model constants) & I9 (Wave32 discipline).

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
#define LDS_STRIDE 36u

// 9 float4 = 36 floats per row block; keeps 16 B alignment for vector loads.
groupshared float4 s_x[2u * LDS_ROWS * 9u];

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
        for (uint t = tid; t < blk_count * 8u; t += 256u) {
            uint blk = t >> 3u;
            uint quad = t & 7u;
            uint col = (blk_start + blk) * 32u + quad * 4u;
            s_x[blk * 9u + quad] = float4(X[col], X[col + 1u], X[col + 2u], X[col + 3u]);
            s_x[LDS_ROWS * 9u + blk * 9u + quad] =
                float4(X[g_K + col], X[g_K + col + 1u], X[g_K + col + 2u], X[g_K + col + 3u]);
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

                uint lds_base = lb * 9u;
                float bs0 = 0.0f, bt0 = 0.0f;
                float bs1 = 0.0f, bt1 = 0.0f;
                float bs2 = 0.0f, bt2 = 0.0f;
                float bs3 = 0.0f, bt3 = 0.0f;

                [unroll] for (uint w = 0u; w < 8u; ++w) {
                    uint word0 = (w < 4u) ? ((w == 0u) ? q0a.x : (w == 1u) ? q0a.y : (w == 2u) ? q0a.z : q0a.w)
                                          : ((w == 4u) ? q0b.x : (w == 5u) ? q0b.y : (w == 6u) ? q0b.z : q0b.w);
                    uint word1 = (w < 4u) ? ((w == 0u) ? q1a.x : (w == 1u) ? q1a.y : (w == 2u) ? q1a.z : q1a.w)
                                          : ((w == 4u) ? q1b.x : (w == 5u) ? q1b.y : (w == 6u) ? q1b.z : q1b.w);
                    uint word2 = (w < 4u) ? ((w == 0u) ? q2a.x : (w == 1u) ? q2a.y : (w == 2u) ? q2a.z : q2a.w)
                                          : ((w == 4u) ? q2b.x : (w == 5u) ? q2b.y : (w == 6u) ? q2b.z : q2b.w);
                    uint word3 = (w < 4u) ? ((w == 0u) ? q3a.x : (w == 1u) ? q3a.y : (w == 2u) ? q3a.z : q3a.w)
                                          : ((w == 4u) ? q3b.x : (w == 5u) ? q3b.y : (w == 6u) ? q3b.z : q3b.w);

                    float4 x0 = s_x[lds_base + w];
                    float4 x1 = s_x[LDS_ROWS * 9u + lds_base + w];

                    [unroll] for (uint j = 0u; j < 4u; ++j) {
                        uint sh = j * 8u;
                        int qv0 = asint(word0 << (24u - sh)) >> 24;
                        int qv1 = asint(word1 << (24u - sh)) >> 24;
                        int qv2 = asint(word2 << (24u - sh)) >> 24;
                        int qv3 = asint(word3 << (24u - sh)) >> 24;

                        float xv0 = (j == 0u) ? x0.x : (j == 1u) ? x0.y : (j == 2u) ? x0.z : x0.w;
                        float xv1 = (j == 0u) ? x1.x : (j == 1u) ? x1.y : (j == 2u) ? x1.z : x1.w;

                        bs0 += float(qv0) * xv0; bt0 += float(qv0) * xv1;
                        bs1 += float(qv1) * xv0; bt1 += float(qv1) * xv1;
                        bs2 += float(qv2) * xv0; bt2 += float(qv2) * xv1;
                        bs3 += float(qv3) * xv0; bt3 += float(qv3) * xv1;
                    }
                }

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
