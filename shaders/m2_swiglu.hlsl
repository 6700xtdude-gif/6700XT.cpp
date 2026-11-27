// Taylormade M2 — Fused SwiGLU activation.
// mode 0: Out[i] = silu(GateUp[i]) * GateUp[g_I + i]
// mode 1: Out[i] = silu(GateUp[i]) * Up[i]

StructuredBuffer<float> GateUp : register(t0);
StructuredBuffer<float> Up     : register(t1);
RWStructuredBuffer<float> Out  : register(u0);

cbuffer Params : register(b0) { uint g_I; uint g_mode; };

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint i = dtid.x;
    if (i < g_I) {
        float g = GateUp[i];
        float u = (g_mode == 0u) ? GateUp[g_I + i] : Up[i];
        float sg = g / (1.0f + exp(-clamp(g, -40.0f, 40.0f)));
        Out[i] = sg * u;
    }
}
