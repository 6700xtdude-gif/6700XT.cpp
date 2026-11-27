// Taylormade M1.2 — Wave32 coalesced streaming read kernel for Infinity Cache (MALL) cliff sweep.
// Each workgroup of 256 threads (8 Wave32s) reads 256 * 8 * 16B = 32 KiB per dispatch.
// Every working-set size tested (4..512 MiB) is an exact multiple of 32 KiB.

ByteAddressBuffer Src : register(t0);
RWByteAddressBuffer Sink : register(u0);
cbuffer Params : register(b0) { uint g_num_vec4; uint g_pass_salt; };

[WaveSize(32)]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint base_vec = gid.x * 2048u + gtid.x;
    uint4 acc = uint4(0u, 0u, 0u, 0u);
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        acc ^= Src.Load4((base_vec + k * 256u) * 16u);
    }
    uint r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    r = WaveActiveBitXor(r);
    if (WaveIsFirstLane() && r == g_pass_salt) {
        Sink.Store(0u, r);
    }
}
