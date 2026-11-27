// Taylormade M3 — Arbitrary-N, Arbitrary-K Wave32 M=4 Q4_G32 GEMM (conflict-free 33-stride LDS, <=17 KiB LDS).
// Spec: SPEC-002 Invariant I1 & I9 (zero model constants).

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Scales  : register(t1);
StructuredBuffer<float> X : register(t2);
RWStructuredBuffer<float> Y : register(u0);

cbuffer GemvParams : register(b0)
{
    uint g_N;
    uint g_K;
    uint g_G;      // g_K / 32
    uint g_M;      // 4 tokens
};

groupshared float s_x[4 * 32 * 33];
groupshared float s_xsum[4 * 32];

#define ACCUM_Q4_M4_WORD(WORD_IDX, BASE_J) \
    { \
        uint u0 = q0.WORD_IDX; \
        uint u1 = q1.WORD_IDX; \
        [unroll] for (uint j = 0u; j < 8u; ++j) { \
            uint sh = j * 4u; \
            float w0 = float((u0 >> sh) & 0xFu); \
            float w1 = float((u1 >> sh) & 0xFu); \
            uint col = (BASE_J) + j; \
            float x0 = s_x[(0u * 32u + lb) * 33u + col]; \
            float x1 = s_x[(1u * 32u + lb) * 33u + col]; \
            float x2 = s_x[(2u * 32u + lb) * 33u + col]; \
            float x3 = s_x[(3u * 32u + lb) * 33u + col]; \
            b0_0 += w0 * x0; b0_1 += w0 * x1; b0_2 += w0 * x2; b0_3 += w0 * x3; \
            b1_0 += w1 * x0; b1_1 += w1 * x1; b1_2 += w1 * x2; b1_3 += w1 * x3; \
        } \
    }

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid      = gtid.x;
    uint wave_id  = tid >> 5u;
    uint lane     = tid & 31u;
    uint row_base = gid.x * 16u + wave_id * 2u;

    uint r0 = min(row_base + 0u, g_N - 1u) * g_G;
    uint r1 = min(row_base + 1u, g_N - 1u) * g_G;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    for (uint blk_start = 0u; blk_start < g_G; blk_start += 32u) {
        uint blk_count = min(32u, g_G - blk_start);
        for (uint lb = wave_id; lb < blk_count; lb += 8u) {
            uint col_off = (blk_start + lb) * 32u + lane;
            [unroll] for (uint m = 0u; m < 4u; ++m) {
                float xv = X[m * g_K + col_off];
                s_x[(m * 32u + lb) * 33u + lane] = xv;
                float xsum = WaveActiveSum(xv);
                if (lane == 0u) {
                    s_xsum[m * 32u + lb] = 8.0f * xsum;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (row_base < g_N) {
            for (uint lb = lane; lb < blk_count; lb += 32u) {
                uint b = blk_start + lb;
                uint blk0 = r0 + b;
                uint blk1 = r1 + b;

                uint4 q0 = Weights.Load4(blk0 * 16u);
                uint4 q1 = Weights.Load4(blk1 * 16u);
                uint sp0 = Scales.Load((blk0 >> 1u) * 4u);
                uint sp1 = Scales.Load((blk1 >> 1u) * 4u);
                float sc0 = f16tof32((blk0 & 1u) ? (sp0 >> 16u) : (sp0 & 0xFFFFu));
                float sc1 = f16tof32((blk1 & 1u) ? (sp1 >> 16u) : (sp1 & 0xFFFFu));

                float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
                float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;

                ACCUM_Q4_M4_WORD(x, 0u)
                ACCUM_Q4_M4_WORD(y, 8u)
                ACCUM_Q4_M4_WORD(z, 16u)
                ACCUM_Q4_M4_WORD(w, 24u)

                a0_0 += sc0 * (b0_0 - s_xsum[0u * 32u + lb]);
                a0_1 += sc0 * (b0_1 - s_xsum[1u * 32u + lb]);
                a0_2 += sc0 * (b0_2 - s_xsum[2u * 32u + lb]);
                a0_3 += sc0 * (b0_3 - s_xsum[3u * 32u + lb]);

                a1_0 += sc1 * (b1_0 - s_xsum[0u * 32u + lb]);
                a1_1 += sc1 * (b1_1 - s_xsum[1u * 32u + lb]);
                a1_2 += sc1 * (b1_2 - s_xsum[2u * 32u + lb]);
                a1_3 += sc1 * (b1_3 - s_xsum[3u * 32u + lb]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float r0_0 = WaveActiveSum(a0_0);
    float r0_1 = WaveActiveSum(a0_1);
    float r0_2 = WaveActiveSum(a0_2);
    float r0_3 = WaveActiveSum(a0_3);
    float r1_0 = WaveActiveSum(a1_0);
    float r1_1 = WaveActiveSum(a1_1);
    float r1_2 = WaveActiveSum(a1_2);
    float r1_3 = WaveActiveSum(a1_3);

    if (lane == 0u) {
        if (row_base + 0u < g_N) {
            Y[0u * g_N + row_base + 0u] = r0_0;
            Y[1u * g_N + row_base + 0u] = r0_1;
            Y[2u * g_N + row_base + 0u] = r0_2;
            Y[3u * g_N + row_base + 0u] = r0_3;
        }
        if (row_base + 1u < g_N) {
            Y[0u * g_N + row_base + 1u] = r1_0;
            Y[1u * g_N + row_base + 1u] = r1_1;
            Y[2u * g_N + row_base + 1u] = r1_2;
            Y[3u * g_N + row_base + 1u] = r1_3;
        }
    }
}
