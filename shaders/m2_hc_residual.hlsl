// Taylormade M2 — Hyper-Connection GatedResidual helpers.
// mode 0: mix + inject weights from (normed, up_low, inj_raw) -> MixedOut[H], InjW[hc_count]
// mode 1: residual combine Hyper[c*H + d] += InjW[c] * SubOut[d]

StructuredBuffer<float> Normed  : register(t0);
StructuredBuffer<float> UpLow   : register(t1);
StructuredBuffer<float> InjRaw  : register(t2);
RWStructuredBuffer<float> OutA  : register(u0); // mode 0: MixedOut[H], mode 1: Hyper[hc*H]
RWStructuredBuffer<float> OutB  : register(u1); // mode 0: InjW[hc]

cbuffer HcParams : register(b0)
{
    uint g_H;
    uint g_hc_count;
    uint g_mode;
    uint g_unused;
};

float FastSigmoid(float v)
{
    return 1.0f / (1.0f + exp(-clamp(v, -40.0f, 40.0f)));
}

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint i = dtid.x;
    if (g_mode == 0u) {
        if (i < g_H) {
            float acc = 0.0f;
            for (uint c = 0u; c < g_hc_count; ++c) {
                uint idx = c * g_H + i;
                float mw = FastSigmoid(UpLow[idx]);
                acc += mw * Normed[idx];
            }
            OutA[i] = acc / float(g_hc_count);
        }
        if (i < g_hc_count) {
            OutB[i] = 2.0f * FastSigmoid(InjRaw[i] / float(g_hc_count));
        }
    } else if (g_mode == 1u) {
        uint total = g_hc_count * g_H;
        if (i < total) {
            uint c = i / g_H;
            uint d = i - c * g_H;
            OutA[i] = OutA[i] + UpLow[c] * Normed[d];
        }
    } else {
        // mode 2: silu(x / hc_count) in-place on OutA[0..g_H-1]
        if (i < g_H) {
            float v = Normed[i] / float(g_hc_count);
            OutA[i] = v / (1.0f + exp(-clamp(v, -40.0f, 40.0f)));
        }
    }
}
