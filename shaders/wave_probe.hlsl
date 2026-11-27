// Taylormade M1.1 — Wave32 execution proof.
// Each thread records what the hardware actually ran it as.
// Built twice: FORCE_WAVE32=1 ([WaveSize(32)], SM 6.6) and driver-default.

RWStructuredBuffer<uint4> Out : register(u0);

#if FORCE_WAVE32
[WaveSize(32)]
#endif
[numthreads(64, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint idx = gid.x * 64 + gtid.x;
    Out[idx] = uint4(WaveGetLaneCount(),        // x: wave width the HW used
                     WaveGetLaneIndex(),        // y: lane id within the wave
                     WaveActiveCountBits(true), // z: active lanes in this wave
                     gtid.x);                   // w: thread id in group
}
