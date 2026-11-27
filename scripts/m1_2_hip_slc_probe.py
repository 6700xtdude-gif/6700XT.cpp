"""
m1_2_hip_slc_probe.py — RDNA 2 (`gfx1031`) MALL Cache-Protection Falsification Test on Windows HIP.

Tests whether streaming 512 MiB of "cold layer weights" with RDNA 2 non-temporal / `SLC=1` cache modifiers
can prevent a 48 MiB "hot KV cache" buffer from being evicted out of the 96 MiB Infinity Cache (MALL).

Compiles 4 streaming weight-read kernels in memory via WHQL-signed `amd_comgr_2.dll` (`amdgcn-amd-amdhsa--gfx1031`):
  1. `stream_temporal`    : standard temporal global_load_dwordx4 (GLC=0, SLC=0, DLC=0 — identical to DX12 HLSL)
  2. `stream_nontemporal` : Clang `__builtin_nontemporal_load`
  3. `stream_asm_slc`     : explicit gfx1031 ISA `global_load_dwordx4 ... off slc`
  4. `stream_asm_glc_slc` : explicit gfx1031 ISA `global_load_dwordx4 ... off glc slc dlc`

Protocol per trial (repeated 15x, taking median single-pass KV read bandwidth):
  Step 1: Warm the 48 MiB KV buffer (3 passes) so it resides inside the 96 MiB MALL.
  Step 2: Run the 512 MiB weight-stream kernel (or skip in Control A: "No Weight Stream").
  Step 3: Time ONE single pass over the 48 MiB KV buffer using GPU hardware events (`hipEventElapsedTime`).
          - ~800-1100 GB/s => KV buffer survived in the 96 MB Infinity Cache!
          - ~300-360  GB/s => KV buffer was evicted to 192-bit GDDR6!
"""

from __future__ import annotations

import ctypes
import json
import os
import statistics
import sys
import time

AMD_COMGR_STATUS_SUCCESS = 0
AMD_COMGR_LANGUAGE_HIP = 3
AMD_COMGR_DATA_KIND_SOURCE = 1
AMD_COMGR_DATA_KIND_DIAGNOSTIC = 4
AMD_COMGR_DATA_KIND_LOG = 5
AMD_COMGR_DATA_KIND_BC = 6
AMD_COMGR_DATA_KIND_RELOCATABLE = 7
AMD_COMGR_DATA_KIND_EXECUTABLE = 8
AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC = 2
AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE = 4
AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE = 7

ISA_GFX1031 = b"amdgcn-amd-amdhsa--gfx1031"

HIP_SOURCE = r"""
typedef unsigned int uint32_t;
typedef uint32_t uint4 __attribute__((ext_vector_type(4)));

extern "C" __attribute__((global))
void fill_buf(uint4* dst, uint32_t n_vec4, uint32_t seed) {
    uint32_t idx = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
    if (idx < n_vec4) {
        uint32_t s = idx * 747796405u + seed;
        dst[idx] = (uint4)(s, s ^ 0x9E3779B9u, s + 12345u, s ^ 0xA5A5A5A5u);
    }
}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void read_kv_temporal(const uint4* __restrict__ src, uint32_t* sink, uint32_t salt) {
    uint32_t base = __builtin_amdgcn_workgroup_id_x() * 2048u + __builtin_amdgcn_workitem_id_x();
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        acc ^= src[base + k * 256u];
    }
    uint32_t r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    if (__builtin_amdgcn_workitem_id_x() == 0u && r == salt) {
        *sink = r;
    }
}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void stream_temporal(const uint4* __restrict__ src, uint32_t* sink, uint32_t salt) {
    uint32_t base = __builtin_amdgcn_workgroup_id_x() * 2048u + __builtin_amdgcn_workitem_id_x();
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        acc ^= src[base + k * 256u];
    }
    uint32_t r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    if (__builtin_amdgcn_workitem_id_x() == 0u && r == salt) {
        *sink = r;
    }
}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void stream_nontemporal(const uint4* __restrict__ src, uint32_t* sink, uint32_t salt) {
    uint32_t base = __builtin_amdgcn_workgroup_id_x() * 2048u + __builtin_amdgcn_workitem_id_x();
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        acc ^= __builtin_nontemporal_load(&src[base + k * 256u]);
    }
    uint32_t r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    if (__builtin_amdgcn_workitem_id_x() == 0u && r == salt) {
        *sink = r;
    }
}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void stream_asm_slc(const uint4* __restrict__ src, uint32_t* sink, uint32_t salt) {
    uint32_t base = __builtin_amdgcn_workgroup_id_x() * 2048u + __builtin_amdgcn_workitem_id_x();
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint4* ptr = src + (base + k * 256u);
        uint4 v;
        asm volatile("global_load_dwordx4 %0, %1, off slc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(ptr));
        acc ^= v;
    }
    uint32_t r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    if (__builtin_amdgcn_workitem_id_x() == 0u && r == salt) {
        *sink = r;
    }
}

extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void stream_asm_glc_slc_dlc(const uint4* __restrict__ src, uint32_t* sink, uint32_t salt) {
    uint32_t base = __builtin_amdgcn_workgroup_id_x() * 2048u + __builtin_amdgcn_workitem_id_x();
    uint4 acc = (uint4)(0u, 0u, 0u, 0u);
    #pragma unroll
    for (uint32_t k = 0; k < 8u; ++k) {
        const uint4* ptr = src + (base + k * 256u);
        uint4 v;
        asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(ptr));
        acc ^= v;
    }
    uint32_t r = (acc.x ^ acc.y) ^ (acc.z ^ acc.w);
    if (__builtin_amdgcn_workitem_id_x() == 0u && r == salt) {
        *sink = r;
    }
}
"""


def compile_hsaco(source: str) -> bytes:
    comgr = ctypes.WinDLL("amd_comgr_2.dll")
    h_t = ctypes.c_uint64
    comgr.amd_comgr_create_data.argtypes = [ctypes.c_int, ctypes.POINTER(h_t)]
    comgr.amd_comgr_release_data.argtypes = [h_t]
    comgr.amd_comgr_set_data.argtypes = [h_t, ctypes.c_size_t, ctypes.c_char_p]
    comgr.amd_comgr_set_data_name.argtypes = [h_t, ctypes.c_char_p]
    comgr.amd_comgr_get_data.argtypes = [h_t, ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p]
    comgr.amd_comgr_create_data_set.argtypes = [ctypes.POINTER(h_t)]
    comgr.amd_comgr_destroy_data_set.argtypes = [h_t]
    comgr.amd_comgr_data_set_add.argtypes = [h_t, h_t]
    comgr.amd_comgr_action_data_count.argtypes = [h_t, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    comgr.amd_comgr_action_data_get_data.argtypes = [h_t, ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(h_t)]
    comgr.amd_comgr_create_action_info.argtypes = [ctypes.POINTER(h_t)]
    comgr.amd_comgr_destroy_action_info.argtypes = [h_t]
    comgr.amd_comgr_action_info_set_isa_name.argtypes = [h_t, ctypes.c_char_p]
    comgr.amd_comgr_action_info_set_language.argtypes = [h_t, ctypes.c_int]
    comgr.amd_comgr_action_info_set_logging.argtypes = [h_t, ctypes.c_bool]
    comgr.amd_comgr_action_info_set_option_list.argtypes = [h_t, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t]
    comgr.amd_comgr_do_action.argtypes = [ctypes.c_int, h_t, h_t, h_t]

    def get_blobs(ds: h_t, kind: int) -> list[bytes]:
        cnt = ctypes.c_size_t(0)
        comgr.amd_comgr_action_data_count(ds, kind, ctypes.byref(cnt))
        out = []
        for i in range(cnt.value):
            d = h_t(0)
            comgr.amd_comgr_action_data_get_data(ds, kind, i, ctypes.byref(d))
            sz = ctypes.c_size_t(0)
            comgr.amd_comgr_get_data(d, ctypes.byref(sz), None)
            buf = ctypes.create_string_buffer(sz.value)
            comgr.amd_comgr_get_data(d, ctypes.byref(sz), buf)
            out.append(buf.raw[: sz.value])
            comgr.amd_comgr_release_data(d)
        return out

    sb = source.encode("utf-8")
    src_d, src_s, bc_s, rel_s, exe_s, info = h_t(0), h_t(0), h_t(0), h_t(0), h_t(0), h_t(0)
    comgr.amd_comgr_create_data(AMD_COMGR_DATA_KIND_SOURCE, ctypes.byref(src_d))
    comgr.amd_comgr_set_data(src_d, len(sb), sb)
    comgr.amd_comgr_set_data_name(src_d, b"slc_probe.hip")
    comgr.amd_comgr_create_data_set(ctypes.byref(src_s))
    comgr.amd_comgr_data_set_add(src_s, src_d)

    comgr.amd_comgr_create_action_info(ctypes.byref(info))
    comgr.amd_comgr_action_info_set_isa_name(info, ISA_GFX1031)
    comgr.amd_comgr_action_info_set_language(info, AMD_COMGR_LANGUAGE_HIP)
    comgr.amd_comgr_action_info_set_logging(info, True)
    opts = (ctypes.c_char_p * 1)(b"-O3")
    comgr.amd_comgr_action_info_set_option_list(info, opts, 1)

    comgr.amd_comgr_create_data_set(ctypes.byref(bc_s))
    rc = comgr.amd_comgr_do_action(AMD_COMGR_ACTION_COMPILE_SOURCE_TO_BC, info, src_s, bc_s)
    if rc != 0:
        for b in get_blobs(bc_s, AMD_COMGR_DATA_KIND_LOG) + get_blobs(bc_s, AMD_COMGR_DATA_KIND_DIAGNOSTIC):
            sys.stderr.write(b.decode("utf-8", "replace") + "\n")
        raise RuntimeError(f"COMPILE_SOURCE_TO_BC failed: {rc}")

    comgr.amd_comgr_destroy_action_info(info)
    info = h_t(0)
    comgr.amd_comgr_create_action_info(ctypes.byref(info))
    comgr.amd_comgr_action_info_set_isa_name(info, ISA_GFX1031)
    cg_opts = (ctypes.c_char_p * 1)(b"-O3")
    comgr.amd_comgr_action_info_set_option_list(info, cg_opts, 1)

    comgr.amd_comgr_create_data_set(ctypes.byref(rel_s))
    rc = comgr.amd_comgr_do_action(AMD_COMGR_ACTION_CODEGEN_BC_TO_RELOCATABLE, info, bc_s, rel_s)
    if rc != 0:
        raise RuntimeError(f"CODEGEN failed: {rc}")

    comgr.amd_comgr_create_data_set(ctypes.byref(exe_s))
    comgr.amd_comgr_action_info_set_option_list(info, None, 0)
    rc = comgr.amd_comgr_do_action(AMD_COMGR_ACTION_LINK_RELOCATABLE_TO_EXECUTABLE, info, rel_s, exe_s)
    if rc != 0:
        raise RuntimeError(f"LINK failed: {rc}")

    exes = get_blobs(exe_s, AMD_COMGR_DATA_KIND_EXECUTABLE)
    for ds in (exe_s, rel_s, bc_s, src_s):
        comgr.amd_comgr_destroy_data_set(ds)
    comgr.amd_comgr_destroy_action_info(info)
    comgr.amd_comgr_release_data(src_d)
    return exes[0]


def main() -> int:
    out_path = sys.argv[1] if len(sys.argv) > 1 else "reports/m1_2_hip_slc_probe.json"
    hsaco = compile_hsaco(HIP_SOURCE)

    hip = ctypes.WinDLL("amdhip64_6.dll")
    hip.hipSetDevice.argtypes = [ctypes.c_int]
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    hip.hipFree.argtypes = [ctypes.c_void_p]
    hip.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    hip.hipModuleUnload.argtypes = [ctypes.c_void_p]
    hip.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    hip.hipModuleLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    hip.hipDeviceSynchronize.argtypes = []
    hip.hipEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    hip.hipEventDestroy.argtypes = [ctypes.c_void_p]
    hip.hipEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    hip.hipEventSynchronize.argtypes = [ctypes.c_void_p]
    hip.hipEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]

    hip.hipSetDevice(0)
    mod = ctypes.c_void_p()
    hbuf = ctypes.create_string_buffer(hsaco, len(hsaco))
    if hip.hipModuleLoadData(ctypes.byref(mod), hbuf) != 0:
        raise RuntimeError("hipModuleLoadData failed")

    fns = {}
    for name in (
        "fill_buf",
        "read_kv_temporal",
        "stream_temporal",
        "stream_nontemporal",
        "stream_asm_slc",
        "stream_asm_glc_slc_dlc",
    ):
        fn = ctypes.c_void_p()
        if hip.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")) != 0:
            raise RuntimeError(f"Missing kernel {name}")
        fns[name] = fn

    kv_bytes = 48 * 1024 * 1024
    wt_bytes = 512 * 1024 * 1024
    d_kv, d_wt, d_sink = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    hip.hipMalloc(ctypes.byref(d_kv), kv_bytes)
    hip.hipMalloc(ctypes.byref(d_wt), wt_bytes)
    hip.hipMalloc(ctypes.byref(d_sink), 256)

    ev0, ev1, ev_w0, ev_w1 = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    for e in (ev0, ev1, ev_w0, ev_w1):
        hip.hipEventCreate(ctypes.byref(e))

    def launch_fill(ptr: ctypes.c_void_p, nbytes: int, seed: int) -> None:
        nvec = ctypes.c_uint32(nbytes // 16)
        sd = ctypes.c_uint32(seed)
        p = ctypes.c_void_p(ptr.value)
        args = (ctypes.c_void_p * 3)(ctypes.addressof(p), ctypes.addressof(nvec), ctypes.addressof(sd))
        hip.hipModuleLaunchKernel(fns["fill_buf"], (nvec.value + 255) // 256, 1, 1, 256, 1, 1, 0, None, args, None)

    launch_fill(d_kv, kv_bytes, 6700)
    launch_fill(d_wt, wt_bytes, 1337)
    hip.hipDeviceSynchronize()

    def launch_read(fn_name: str, ptr: ctypes.c_void_p, nbytes: int) -> None:
        p = ctypes.c_void_p(ptr.value)
        sk = ctypes.c_void_p(d_sink.value)
        salt = ctypes.c_uint32(0xDEADBEEF)
        args = (ctypes.c_void_p * 3)(ctypes.addressof(p), ctypes.addressof(sk), ctypes.addressof(salt))
        groups = nbytes // (2048 * 16)
        hip.hipModuleLaunchKernel(fns[fn_name], groups, 1, 1, 256, 1, 1, 0, None, args, None)

    cases = [
        ("control_hot_mall_no_weights", None),
        ("weights_512mib_temporal", "stream_temporal"),
        ("weights_512mib_builtin_nontemporal", "stream_nontemporal"),
        ("weights_512mib_asm_slc", "stream_asm_slc"),
        ("weights_512mib_asm_glc_slc_dlc", "stream_asm_glc_slc_dlc"),
    ]

    print("[M1.2b] Windows HIP gfx1031 MALL Protection Test (48 MiB KV vs 512 MiB Weight Stream)")
    print(f"  {'Case':<36} | {'KV Pass1 GB/s':>13} | {'KV Pass1 ms':>11} | {'Wt Stream GB/s':>14}")
    print("  " + "-" * 82)

    results = []
    for label, wt_fn in cases:
        kv_gbps_list = []
        wt_gbps_list = []
        for _ in range(15):
            # 1. Warm 48 MiB KV buffer into 96 MiB MALL (4 passes)
            for _ in range(4):
                launch_read("read_kv_temporal", d_kv, kv_bytes)
            # 2. Optional 512 MiB weight stream
            if wt_fn is not None:
                hip.hipEventRecord(ev_w0, None)
                launch_read(wt_fn, d_wt, wt_bytes)
                hip.hipEventRecord(ev_w1, None)
            # 3. Single-pass read of 48 MiB KV buffer
            hip.hipEventRecord(ev0, None)
            launch_read("read_kv_temporal", d_kv, kv_bytes)
            hip.hipEventRecord(ev1, None)
            hip.hipEventSynchronize(ev1)

            ms_kv = ctypes.c_float(0.0)
            hip.hipEventElapsedTime(ctypes.byref(ms_kv), ev0, ev1)
            kv_gbps_list.append((kv_bytes / 1e9) / (ms_kv.value / 1000.0))

            if wt_fn is not None:
                ms_wt = ctypes.c_float(0.0)
                hip.hipEventElapsedTime(ctypes.byref(ms_wt), ev_w0, ev_w1)
                wt_gbps_list.append((wt_bytes / 1e9) / (ms_wt.value / 1000.0))

        med_kv = statistics.median(kv_gbps_list)
        med_kv_ms = (kv_bytes / 1e9) / med_kv * 1000.0
        med_wt = statistics.median(wt_gbps_list) if wt_gbps_list else 0.0
        print(f"  {label:<36} | {med_kv:>13.2f} | {med_kv_ms:>11.4f} | {med_wt:>14.2f}")
        results.append({
            "case": label,
            "weight_kernel": wt_fn,
            "kv_48mib_pass1_median_gbps": round(med_kv, 2),
            "kv_48mib_pass1_max_gbps": round(max(kv_gbps_list), 2),
            "kv_48mib_pass1_ms": round(med_kv_ms, 4),
            "weight_512mib_stream_median_gbps": round(med_wt, 2),
        })

    for e in (ev0, ev1, ev_w0, ev_w1):
        hip.hipEventDestroy(e)
    hip.hipFree(d_sink)
    hip.hipFree(d_wt)
    hip.hipFree(d_kv)
    hip.hipModuleUnload(mod)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = {
        "tool": "Taylormade m1_2_hip_slc_probe",
        "timestamp_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "isa": "amdgcn-amd-amdhsa--gfx1031",
        "kv_buffer_mib": 48,
        "weight_stream_mib": 512,
        "trials_per_case": 15,
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(f"  Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
