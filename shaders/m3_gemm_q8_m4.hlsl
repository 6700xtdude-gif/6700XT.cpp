// Taylormade M4 - Q8_G32 four-row GEMM for chunked prefill (M=4).
//
// One dispatch multiplies W[N,K] (Q8_G32) by four activation rows at once, so
// each weight byte is read once per four tokens instead of once per token. This
// is the dense half of the prefill plan (reports/PREFILL_GEMM_PLAN_2026-11-28.md);
// expert weights stay on the existing per-token path.
//
// Layout mirrors m3_gemm_q8_m2_v2.hlsl (float4 LDS, 9 quads per 32-weight block,
// per-block scale applied before the horizontal sum so results stay bit-identical
// to the M=1 GEMV). LDS: 4 * 32 * 9 * 16 B = 18 KiB (< 24 KiB).
//
// g_N rows, g_K columns, g_G = g_K/32 groups, X [4*K], Y [4*N].

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Scales  : register(t1);
StructuredBuffer<float> X : register(t2);   // [4 * K], row-major
RWStructuredBuffer<float> Y : register(u0); // [4 * N], row-major

cbuffer GemvParams : register(b0)
{
    uint g_N;
    uint g_K;
    uint g_G;
    uint g_M;  // 4
};

#define LDS_ROWS 32u
#define ROW_STRIDE (LDS_ROWS * 9u)

groupshared float4 s_x[4u * ROW_STRIDE];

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

    // a<row><token>
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    for (uint blk_start = 0u; blk_start < g_G; blk_start += LDS_ROWS) {
        uint blk_count = min(LDS_ROWS, g_G - blk_start);

        for (uint t = tid; t < 4u * ROW_STRIDE; t += 256u) {
            uint m    = t / ROW_STRIDE;
            uint rem  = t - m * ROW_STRIDE;
            uint blk  = rem / 9u;
            uint quad = rem - blk * 9u;
            if (blk >= blk_count) continue;
            uint col = (blk_start + blk) * 32u + quad * 4u;
            // quad 8 is LDS padding (never read by the compute loop); do not read
            // past the last block of K, which faults on a raw root SRV.
            s_x[t] = (quad < 8u)
                         ? float4(X[m * g_K + col], X[m * g_K + col + 1u],
                                  X[m * g_K + col + 2u], X[m * g_K + col + 3u])
                         : float4(0.0f, 0.0f, 0.0f, 0.0f);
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

                uint base = lb * 9u;
                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                float s20 = 0.0f, s21 = 0.0f, s22 = 0.0f, s23 = 0.0f;
                float s30 = 0.0f, s31 = 0.0f, s32 = 0.0f, s33 = 0.0f;

                [unroll] for (uint w = 0u; w < 8u; ++w) {
                    uint word0 = (w < 4u) ? ((w == 0u) ? q0a.x : (w == 1u) ? q0a.y : (w == 2u) ? q0a.z : q0a.w)
                                          : ((w == 4u) ? q0b.x : (w == 5u) ? q0b.y : (w == 6u) ? q0b.z : q0b.w);
                    uint word1 = (w < 4u) ? ((w == 0u) ? q1a.x : (w == 1u) ? q1a.y : (w == 2u) ? q1a.z : q1a.w)
                                          : ((w == 4u) ? q1b.x : (w == 5u) ? q1b.y : (w == 6u) ? q1b.z : q1b.w);
                    uint word2 = (w < 4u) ? ((w == 0u) ? q2a.x : (w == 1u) ? q2a.y : (w == 2u) ? q2a.z : q2a.w)
                                          : ((w == 4u) ? q2b.x : (w == 5u) ? q2b.y : (w == 6u) ? q2b.z : q2b.w);
                    uint word3 = (w < 4u) ? ((w == 0u) ? q3a.x : (w == 1u) ? q3a.y : (w == 2u) ? q3a.z : q3a.w)
                                          : ((w == 4u) ? q3b.x : (w == 5u) ? q3b.y : (w == 6u) ? q3b.z : q3b.w);

                    float4 x0 = s_x[0u * ROW_STRIDE + base + w];
                    float4 x1 = s_x[1u * ROW_STRIDE + base + w];
                    float4 x2 = s_x[2u * ROW_STRIDE + base + w];
                    float4 x3 = s_x[3u * ROW_STRIDE + base + w];

                    [unroll] for (uint j = 0u; j < 4u; ++j) {
                        uint sh = j * 8u;
                        int qv0 = asint(word0 << (24u - sh)) >> 24;
                        int qv1 = asint(word1 << (24u - sh)) >> 24;
                        int qv2 = asint(word2 << (24u - sh)) >> 24;
                        int qv3 = asint(word3 << (24u - sh)) >> 24;

                        float v0 = (j == 0u) ? x0.x : (j == 1u) ? x0.y : (j == 2u) ? x0.z : x0.w;
                        float v1 = (j == 0u) ? x1.x : (j == 1u) ? x1.y : (j == 2u) ? x1.z : x1.w;
                        float v2 = (j == 0u) ? x2.x : (j == 1u) ? x2.y : (j == 2u) ? x2.z : x2.w;
                        float v3 = (j == 0u) ? x3.x : (j == 1u) ? x3.y : (j == 2u) ? x3.z : x3.w;

                        s00 += float(qv0) * v0; s01 += float(qv0) * v1;
                        s02 += float(qv0) * v2; s03 += float(qv0) * v3;
                        s10 += float(qv1) * v0; s11 += float(qv1) * v1;
                        s12 += float(qv1) * v2; s13 += float(qv1) * v3;
                        s20 += float(qv2) * v0; s21 += float(qv2) * v1;
                        s22 += float(qv2) * v2; s23 += float(qv2) * v3;
                        s30 += float(qv3) * v0; s31 += float(qv3) * v1;
                        s32 += float(qv3) * v2; s33 += float(qv3) * v3;
                    }
                }

                a00 += sc0 * s00; a01 += sc0 * s01; a02 += sc0 * s02; a03 += sc0 * s03;
                a10 += sc1 * s10; a11 += sc1 * s11; a12 += sc1 * s12; a13 += sc1 * s13;
                a20 += sc2 * s20; a21 += sc2 * s21; a22 += sc2 * s22; a23 += sc2 * s23;
                a30 += sc3 * s30; a31 += sc3 * s31; a32 += sc3 * s32; a33 += sc3 * s33;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float t00 = WaveActiveSum(a00), t01 = WaveActiveSum(a01);
    float t02 = WaveActiveSum(a02), t03 = WaveActiveSum(a03);
    float t10 = WaveActiveSum(a10), t11 = WaveActiveSum(a11);
    float t12 = WaveActiveSum(a12), t13 = WaveActiveSum(a13);
    float t20 = WaveActiveSum(a20), t21 = WaveActiveSum(a21);
    float t22 = WaveActiveSum(a22), t23 = WaveActiveSum(a23);
    float t30 = WaveActiveSum(a30), t31 = WaveActiveSum(a31);
    float t32 = WaveActiveSum(a32), t33 = WaveActiveSum(a33);

    if (lane == 0u) {
        uint row = row_base;
        if (row + 0u < g_N) {
            Y[row + 0u] = t00; Y[g_N + row + 0u] = t01;
            Y[2u * g_N + row + 0u] = t02; Y[3u * g_N + row + 0u] = t03;
        }
        if (row + 1u < g_N) {
            Y[row + 1u] = t10; Y[g_N + row + 1u] = t11;
            Y[2u * g_N + row + 1u] = t12; Y[3u * g_N + row + 1u] = t13;
        }
        if (row + 2u < g_N) {
            Y[row + 2u] = t20; Y[g_N + row + 2u] = t21;
            Y[2u * g_N + row + 2u] = t22; Y[3u * g_N + row + 2u] = t23;
        }
        if (row + 3u < g_N) {
            Y[row + 3u] = t30; Y[g_N + row + 3u] = t31;
            Y[2u * g_N + row + 3u] = t32; Y[3u * g_N + row + 3u] = t33;
        }
    }
}
