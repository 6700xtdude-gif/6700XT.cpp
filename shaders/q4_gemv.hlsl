// Taylormade M1.3 — Native RDNA 2 Wave32 Q4-Group32 GEMV kernel v2 (Conflict-Free 33-Stride LDS + 4-Row Tiling).
//
// RDNA 2 silicon optimizations over naive v1:
//   1. 33-float LDS stride (`s_x[blk * 33 + j]`): eliminates the 32-way RDNA 2 LDS bank conflict where
//      lanes 0..31 reading `blk * 32 + j` all hit bank `j` simultaneously.
//   2. Pre-summed block zero-point (`s_xsum[blk]` via WaveActiveSum during load): removes 32 `- 8.0f` ops/block.
//   3. 4-row register tiling per Wave32 (32 output rows per 256-thread workgroup): reuses each LDS load 4x
//      and issues 4 coalesced 512B `Load4` bursts in flight per wave.
//   4. Compact 21.8 KiB LDS footprint (supports K <= 5120), unlocking 3 workgroups/WGP occupancy on Navi 22.

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Scales  : register(t1);
StructuredBuffer<float> X : register(t2);
RWStructuredBuffer<float> Y : register(u0);

cbuffer GemvParams : register(b0)
{
    uint g_N;      // output rows
    uint g_K;      // input cols (multiple of 32, <= 5120)
    uint g_G;      // g_K / 32 blocks per row (even, <= 160)
    uint g_unused;
};

groupshared float s_x[160 * 33];
groupshared float s_xsum[160];

#define ACCUM_WORD(WORD_IDX, BASE_J) \
    { \
        uint u0 = q0.WORD_IDX, u1 = q1.WORD_IDX, u2 = q2.WORD_IDX, u3 = q3.WORD_IDX; \
        [unroll] for (uint j = 0u; j < 8u; ++j) { \
            float xv = s_x[lds_base + (BASE_J) + j]; \
            uint sh = j * 4u; \
            bs0 += float((u0 >> sh) & 0xFu) * xv; \
            bs1 += float((u1 >> sh) & 0xFu) * xv; \
            bs2 += float((u2 >> sh) & 0xFu) * xv; \
            bs3 += float((u3 >> sh) & 0xFu) * xv; \
        } \
    }

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint tid     = gtid.x;
    uint wave_id = tid >> 5u;   // 0..7
    uint lane    = tid & 31u;   // 0..31

    for (uint blk = wave_id; blk < g_G; blk += 8u) {
        float xv = X[blk * 32u + lane];
        s_x[blk * 33u + lane] = xv;
        float xsum = WaveActiveSum(xv);
        if (lane == 0u) {
            s_xsum[blk] = 8.0f * xsum;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint row_base = gid.x * 32u + wave_id * 4u;
    if (row_base >= g_N) {
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (row_base + 3u < g_N) {
        uint r0 = (row_base + 0u) * g_G;
        uint r1 = (row_base + 1u) * g_G;
        uint r2 = (row_base + 2u) * g_G;
        uint r3 = (row_base + 3u) * g_G;

        for (uint b = lane; b < g_G; b += 32u) {
            uint b0 = r0 + b, b1 = r1 + b, b2 = r2 + b, b3 = r3 + b;

            uint4 q0 = Weights.Load4(b0 * 16u);
            uint4 q1 = Weights.Load4(b1 * 16u);
            uint4 q2 = Weights.Load4(b2 * 16u);
            uint4 q3 = Weights.Load4(b3 * 16u);

            uint sp0 = Scales.Load((b0 >> 1u) * 4u);
            uint sp1 = Scales.Load((b1 >> 1u) * 4u);
            uint sp2 = Scales.Load((b2 >> 1u) * 4u);
            uint sp3 = Scales.Load((b3 >> 1u) * 4u);

            float sc0 = f16tof32((b0 & 1u) ? (sp0 >> 16u) : (sp0 & 0xFFFFu));
            float sc1 = f16tof32((b1 & 1u) ? (sp1 >> 16u) : (sp1 & 0xFFFFu));
            float sc2 = f16tof32((b2 & 1u) ? (sp2 >> 16u) : (sp2 & 0xFFFFu));
            float sc3 = f16tof32((b3 & 1u) ? (sp3 >> 16u) : (sp3 & 0xFFFFu));

            uint lds_base = b * 33u;
            float xsum8 = s_xsum[b];
            float bs0 = 0.0f, bs1 = 0.0f, bs2 = 0.0f, bs3 = 0.0f;

            ACCUM_WORD(x, 0u)
            ACCUM_WORD(y, 8u)
            ACCUM_WORD(z, 16u)
            ACCUM_WORD(w, 24u)

            acc0 += sc0 * (bs0 - xsum8);
            acc1 += sc1 * (bs1 - xsum8);
            acc2 += sc2 * (bs2 - xsum8);
            acc3 += sc3 * (bs3 - xsum8);
        }

        float s0 = WaveActiveSum(acc0);
        float s1 = WaveActiveSum(acc1);
        float s2 = WaveActiveSum(acc2);
        float s3 = WaveActiveSum(acc3);
        if (lane == 0u) {
            Y[row_base + 0u] = s0;
            Y[row_base + 1u] = s1;
            Y[row_base + 2u] = s2;
            Y[row_base + 3u] = s3;
        }
    }
}
