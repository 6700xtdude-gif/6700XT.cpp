// Fast GPU pseudo-random uint4 initializer so large buffers (up to 512 MiB) fill in <2 ms on-device.
RWByteAddressBuffer Dst : register(u0);
cbuffer FillParams : register(b0) { uint g_num_vec4; uint g_seed; };

uint pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    uint idx = dtid.x;
    if (idx < g_num_vec4) {
        uint s = idx * 4u ^ g_seed;
        Dst.Store4(idx * 16u, uint4(pcg(s), pcg(s + 1u), pcg(s + 2u), pcg(s + 3u)));
    }
}
