cmake_minimum_required(VERSION 3.25)
project(Taylormade LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DXC_EXE)
  find_program(DXC_EXE NAMES dxc dxc.exe)
endif()
if(NOT DXC_EXE)
  # CI machines have the Windows SDK but not dxc on PATH; pick the newest one.
  file(GLOB _tm_dxc_candidates
       "$ENV{ProgramFiles\(x86\)}/Windows Kits/10/bin/*/x64/dxc.exe"
       "$ENV{ProgramFiles}/Windows Kits/10/bin/*/x64/dxc.exe")
  if(_tm_dxc_candidates)
    list(SORT _tm_dxc_candidates)
    list(GET _tm_dxc_candidates -1 DXC_EXE)
  endif()
endif()
if(NOT DXC_EXE)
  message(FATAL_ERROR "dxc.exe not found. Pass -DDXC_EXE=<path>; it ships with the Windows SDK.")
endif()
message(STATUS "Taylormade: dxc = ${DXC_EXE}")

# QSA kernel LDS capacities. Kernel limits, not model dimensions: they bound how
# much a workgroup holds in groupshared memory, and must agree between dxc and C++.
set(TM_QSA_MAX_SEQ 4096 CACHE STRING "QSA attention: max sequence length held in LDS")
set(TM_QSA_MAX_HEAD_DIM 256 CACHE STRING "QSA attention: max head dim held in LDS")
set(TM_QSA_INDEXER_FLOATS 512 CACHE STRING "QSA indexer: heads * head dim")
set(TM_QSA_MAX_INDEXER_HEAD_DIM 128 CACHE STRING "QSA indexer: max indexer head dim per thread")
set(TM_MOE_MAX_EXPERTS 1024 CACHE STRING "MoE router: max experts held in LDS")
add_compile_definitions(TM_QSA_MAX_SEQ=${TM_QSA_MAX_SEQ}
                        TM_QSA_MAX_HEAD_DIM=${TM_QSA_MAX_HEAD_DIM}
                        TM_QSA_INDEXER_FLOATS=${TM_QSA_INDEXER_FLOATS}
                        TM_QSA_MAX_INDEXER_HEAD_DIM=${TM_QSA_MAX_INDEXER_HEAD_DIM}
                        TM_MOE_MAX_EXPERTS=${TM_MOE_MAX_EXPERTS})

set(TM_GEN ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${TM_GEN})

function(tm_shader out_var name src entry profile)
  add_custom_command(
    OUTPUT ${TM_GEN}/${name}.h
    COMMAND ${DXC_EXE} -T ${profile} -E ${entry} -HV 2021 -O3 ${ARGN}
            -Vn g_${name} -Fh ${TM_GEN}/${name}.h ${src}
    DEPENDS ${src}
    COMMENT "dxc ${name} (${profile})"
    VERBATIM)
  set(${out_var} ${TM_GEN}/${name}.h PARENT_SCOPE)
endfunction()

function(tm_dx12_target tgt)
  target_include_directories(${tgt} PRIVATE ${TM_GEN} ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(${tgt} PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(${tgt} PRIVATE /W4 /permissive- /utf-8 /EHsc)
  target_link_libraries(${tgt} PRIVATE d3d12 dxgi dxguid)
endfunction()

# M1 Shaders
tm_shader(SH_WAVE32  wave_probe32       ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6 -DFORCE_WAVE32=1)
tm_shader(SH_WAVEDEF wave_probe_default ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6)
tm_shader(SH_FILL    fill_u32           ${CMAKE_SOURCE_DIR}/shaders/fill_u32.hlsl   main cs_6_6)
tm_shader(SH_CACHEBW cache_bw           ${CMAKE_SOURCE_DIR}/shaders/cache_bw.hlsl   main cs_6_6)
tm_shader(SH_Q4GEMV  q4_gemv            ${CMAKE_SOURCE_DIR}/shaders/q4_gemv.hlsl    main cs_6_6)

# M2 Shaders (100% shape-agnostic per SPEC-002 Invariant I1 & I9)
tm_shader(SH_M2_F32    m2_gemv_f32    ${CMAKE_SOURCE_DIR}/shaders/m2_gemv_f32.hlsl    main cs_6_6)
tm_shader(SH_M2_Q8     m2_gemv_q8     ${CMAKE_SOURCE_DIR}/shaders/m2_gemv_q8.hlsl     main cs_6_6)
tm_shader(SH_M2_Q4     m2_gemv_q4     ${CMAKE_SOURCE_DIR}/shaders/m2_gemv_q4.hlsl     main cs_6_6)
tm_shader(SH_M2_Q3     m2_gemv_q3     ${CMAKE_SOURCE_DIR}/shaders/m2_gemv_q3.hlsl     main cs_6_6)
tm_shader(SH_M2_SWIGLU m2_swiglu      ${CMAKE_SOURCE_DIR}/shaders/m2_swiglu.hlsl      main cs_6_6)
tm_shader(SH_M2_NORMS  m2_norms       ${CMAKE_SOURCE_DIR}/shaders/m2_norms.hlsl       main cs_6_6)
tm_shader(SH_M2_HC     m2_hc_residual ${CMAKE_SOURCE_DIR}/shaders/m2_hc_residual.hlsl main cs_6_6)
tm_shader(SH_M2_GDN    m2_gdn_decode  ${CMAKE_SOURCE_DIR}/shaders/m2_gdn_decode.hlsl  main cs_6_6)
tm_shader(SH_M2_QSA    m2_qsa_attn    ${CMAKE_SOURCE_DIR}/shaders/m2_qsa_attn.hlsl    main cs_6_6
  -DTM_QSA_MAX_SEQ=${TM_QSA_MAX_SEQ} -DTM_QSA_MAX_HEAD_DIM=${TM_QSA_MAX_HEAD_DIM}
  -DTM_QSA_INDEXER_FLOATS=${TM_QSA_INDEXER_FLOATS}
  -DTM_QSA_MAX_INDEXER_HEAD_DIM=${TM_QSA_MAX_INDEXER_HEAD_DIM})
tm_shader(SH_M2_MOE    m2_moe_router  ${CMAKE_SOURCE_DIR}/shaders/m2_moe_router.hlsl  main cs_6_6
  -DTM_MOE_MAX_EXPERTS=${TM_MOE_MAX_EXPERTS})

# M3 Shaders
tm_shader(SH_M3_Q4M4   m3_gemm_q4_m4  ${CMAKE_SOURCE_DIR}/shaders/m3_gemm_q4_m4.hlsl  main cs_6_6)
tm_shader(SH_M3_Q8M2   m3_gemm_q8_m2  ${CMAKE_SOURCE_DIR}/shaders/m3_gemm_q8_m2.hlsl  main cs_6_6)
tm_shader(SH_M3_Q8M2V2 m3_gemm_q8_m2_v2 ${CMAKE_SOURCE_DIR}/shaders/m3_gemm_q8_m2_v2.hlsl main cs_6_6)
tm_shader(SH_M3_Q8M4   m3_gemm_q8_m4  ${CMAKE_SOURCE_DIR}/shaders/m3_gemm_q8_m4.hlsl  main cs_6_6)

# M1 — Device lock, caps, WDDM residency, Wave32 proof
add_executable(n22_probe src/probe/main.cpp ${SH_WAVE32} ${SH_WAVEDEF})
tm_dx12_target(n22_probe)

# M1.2 — Multi-point Infinity Cache (MALL) bandwidth sweep
add_executable(n22_m12_cache src/bench/m1_2_cache.cpp ${SH_FILL} ${SH_CACHEBW})
tm_dx12_target(n22_m12_cache)

# M1.3 — Wave32 Q4-Group32 GEMV + WDDM 48-layer submission overhead
add_executable(n22_m13_gemv src/bench/m1_3_gemv.cpp ${SH_FILL} ${SH_Q4GEMV})
tm_dx12_target(n22_m13_gemv)

# M1.4 — DirectStorage 1.3.0 vs Zero-Dep Win32 + ReBAR / CopyQueue NVMe->VRAM shootout
set(DSTORAGE_DIR ${CMAKE_SOURCE_DIR}/packages/DirectStorage/native)
if(EXISTS "${DSTORAGE_DIR}/include/dstorage.h")
  add_executable(n22_m14_io src/bench/m1_4_io.cpp)
  tm_dx12_target(n22_m14_io)
  target_include_directories(n22_m14_io PRIVATE "${DSTORAGE_DIR}/include")
  target_link_libraries(n22_m14_io PRIVATE "${DSTORAGE_DIR}/lib/x64/dstorage.lib")
  add_custom_command(TARGET n22_m14_io POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${DSTORAGE_DIR}/bin/x64/dstorage.dll"
      "${DSTORAGE_DIR}/bin/x64/dstoragecore.dll"
      "$<TARGET_FILE_DIR:n22_m14_io>"
    COMMENT "Stage DirectStorage x64 runtime DLLs")
endif()

# M2 — Hybrid Layer Equivalence + K2 Split-Plane Benchmark
add_executable(n22_m2_verify
  src/bench/m2_layer_verify.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m2_verify)
target_compile_options(n22_m2_verify PRIVATE /arch:AVX2)
target_link_libraries(n22_m2_verify PRIVATE bcrypt)

# M3.0 — Live Hardware Options Shootout (S1-S3 Sync/Lookahead + MALL/M=4 Sweep)
add_executable(n22_m3_opt_probe
  src/bench/m3_0_options_probe.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m3_opt_probe)
target_compile_options(n22_m3_opt_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_m3_opt_probe PRIVATE bcrypt winhttp)

# M3.1 — 48-layer depth-loop orchestrator canary (S1 vs fused S2, determinism gate I7)
add_executable(n22_m31_depth
  src/bench/m3_1_depth.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m31_depth)
target_compile_options(n22_m31_depth PRIVATE /arch:AVX2)
target_link_libraries(n22_m31_depth PRIVATE bcrypt)

# M3.3 — Two-token interleave (hide the AVX2 expert wait behind the other stream's dense pass)
add_executable(n22_m33_interleave
  src/bench/m3_3_interleave.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m33_interleave)
target_compile_options(n22_m33_interleave PRIVATE /arch:AVX2)
target_link_libraries(n22_m33_interleave PRIVATE bcrypt)

# M3.4 — MTP k=2 dense-path feasibility (Q8 two-row GEMM vs two GEMV passes)
add_executable(n22_m34_m2_probe
  src/bench/m3_4_m2_probe.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4} ${SH_M3_Q8M2} ${SH_M3_Q8M2V2})
tm_dx12_target(n22_m34_m2_probe)
target_compile_options(n22_m34_m2_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_m34_m2_probe PRIVATE bcrypt)

# M3.6 - Routing concentration & temporal locality probe
add_executable(n22_m36_routing
  src/bench/m3_6_routing.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m36_routing)
target_compile_options(n22_m36_routing PRIVATE /arch:AVX2)
target_link_libraries(n22_m36_routing PRIVATE bcrypt)

# M3.7 - LRU expert residency prototype
add_executable(n22_m37_lru
  src/bench/m3_7_lru.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m37_lru)
target_compile_options(n22_m37_lru PRIVATE /arch:AVX2)
target_link_libraries(n22_m37_lru PRIVATE bcrypt)

# M3.8 - QSA attention cost attribution
add_executable(n22_m38_attn_cost
  src/bench/m3_8_attn_cost.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m38_attn_cost)
target_compile_options(n22_m38_attn_cost PRIVATE /arch:AVX2)
target_link_libraries(n22_m38_attn_cost PRIVATE bcrypt)

# Tokenizer oracle test
add_executable(n22_tok_test src/bench/tok_test.cpp src/core/tokenizer.cpp)
target_include_directories(n22_tok_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(n22_tok_test PRIVATE /W4 /permissive- /utf-8 /EHsc)

# Gate 2 - OpenAI-compatible server (stub model or real/synthetic graph)
add_executable(n22_serve
  src/serve/n22_serve.cpp
  src/serve/graph_model.cpp
  src/core/tokenizer.cpp
  src/core/sampler.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_serve)
target_compile_definitions(n22_serve PRIVATE NOMINMAX)
target_compile_options(n22_serve PRIVATE /arch:AVX2)
target_link_libraries(n22_serve PRIVATE bcrypt ws2_32)

# M3.10 - synthetic graph orchestration canary (embed -> layers -> lm_head -> sample)
add_executable(n22_graph_canary
  src/bench/m3_10_graph.cpp
  src/serve/graph_model.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/tokenizer.cpp
  src/core/sampler.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_graph_canary)
target_compile_options(n22_graph_canary PRIVATE /arch:AVX2)
target_link_libraries(n22_graph_canary PRIVATE bcrypt)

# M4 - safetensors reader verification (oracle: M2 TMFX real-weight fixture)
add_executable(n22_st_test
  src/bench/st_reader_test.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp)
tm_dx12_target(n22_st_test)
target_link_libraries(n22_st_test PRIVATE bcrypt)

# M4 - PLE n-gram index verification against the reference oracle
add_executable(n22_ple_index_test
  src/bench/ple_index_test.cpp
  src/core/ple.cpp)
tm_dx12_target(n22_ple_index_test)
target_link_libraries(n22_ple_index_test PRIVATE bcrypt)

# M4 - PLE layer numeric verification against the reference forward pass
add_executable(n22_ple_layer_test
  src/bench/ple_layer_test.cpp
  src/core/ple_layer.cpp)
tm_dx12_target(n22_ple_layer_test)
target_link_libraries(n22_ple_layer_test PRIVATE bcrypt)

# M4 - real safetensors -> .n22 packer with structural + numeric validation
add_executable(n22_pack_real
  src/tools/pack_real.cpp
  src/core/model_spec.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/pack_roles.cpp
  src/pack/shard_pack.cpp)
tm_dx12_target(n22_pack_real)
target_link_libraries(n22_pack_real PRIVATE bcrypt)

# M4 - QSA sparse indexer coverage probe (drives a real layer past indexer_budget)
add_executable(n22_qsa_index_probe
  src/bench/qsa_index_probe.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_qsa_index_probe)
target_compile_options(n22_qsa_index_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_qsa_index_probe PRIVATE bcrypt)

# M4 - assemble one complete layer store from all shards that hold it
add_executable(n22_pack_layer
  src/tools/pack_layer.cpp
  src/core/model_spec.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/pack_roles.cpp
  src/pack/shard_pack.cpp)
tm_dx12_target(n22_pack_layer)
target_link_libraries(n22_pack_layer PRIVATE bcrypt)

# M4 - PLE row store (row-addressed, 16 lookups per token)
add_executable(n22_ple_store_test
  src/bench/ple_store_test.cpp
  src/pack/ple_store.cpp)
tm_dx12_target(n22_ple_store_test)
target_link_libraries(n22_ple_store_test PRIVATE bcrypt)

# M4 - build the PLE n-gram row store from the real checkpoint
add_executable(n22_pack_ple
  src/tools/pack_ple.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/ple_store.cpp)
tm_dx12_target(n22_pack_ple)
target_link_libraries(n22_pack_ple PRIVATE bcrypt)

# M4 - pack non-layer global tensors (hyper_connection_mixer, embed_tokens, lm_head)
add_executable(n22_pack_globals
  src/tools/pack_globals.cpp
  src/core/model_spec.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp)
tm_dx12_target(n22_pack_globals)
target_link_libraries(n22_pack_globals PRIVATE bcrypt)

# M4 - pre-build fixes verification suite
add_executable(n22_m4_fixes_test
  src/bench/m4_fixes_test.cpp
  src/serve/graph_model.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_m4_fixes_test)
target_compile_options(n22_m4_fixes_test PRIVATE /arch:AVX2)
target_link_libraries(n22_m4_fixes_test PRIVATE bcrypt)

# KV / GDN rollback determinism test (Part B): RollbackRestoresBitIdenticalState + negative controls
# Uses specs/synthetic_tiny.model_spec.json (no external model downloads); temperature=0 equivalent.
add_executable(n22_rollback_test
  src/bench/rollback_test.cpp
  src/serve/graph_model.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/io/safetensors.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_rollback_test)
target_compile_options(n22_rollback_test PRIVATE /arch:AVX2)
target_link_libraries(n22_rollback_test PRIVATE bcrypt)

# MTP draft head - 1-prompt falsification probe (n22_mtp_probe)
add_executable(n22_mtp_probe
  src/bench/mtp_probe.cpp
  src/serve/graph_model.cpp
  src/core/tokenizer.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_mtp_probe)
target_compile_options(n22_mtp_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_mtp_probe PRIVATE bcrypt)

# Expert-residency premise probe (router top-k histogram over real prompts)
add_executable(n22_routing_hist
  src/bench/routing_hist.cpp
  src/serve/graph_model.cpp
  src/core/tokenizer.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_routing_hist)
target_compile_options(n22_routing_hist PRIVATE /arch:AVX2)
target_link_libraries(n22_routing_hist PRIVATE bcrypt)

# Expert-residency A/B (decode ms/token at a given hot tier / ranked hot set)
add_executable(n22_hot_bench
  src/bench/hot_bench.cpp
  src/serve/graph_model.cpp
  src/core/tokenizer.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_hot_bench)
target_compile_options(n22_hot_bench PRIVATE /arch:AVX2)
target_link_libraries(n22_hot_bench PRIVATE bcrypt)

# Q8 M=4 dense GEMM probe (chunked-prefill gate)
add_executable(n22_gemm_m4_probe
  src/bench/gemm_m4_probe.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q8M4})
tm_dx12_target(n22_gemm_m4_probe)
target_compile_options(n22_gemm_m4_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_gemm_m4_probe PRIVATE bcrypt)

# Two-token wavefront verify: exactness vs sequential + cost ratio
add_executable(n22_pair_probe  src/bench/pair_probe.cpp
  src/serve/graph_model.cpp
  src/core/tokenizer.cpp
  src/core/layer_runtime.cpp
  src/core/model_spec.cpp
  src/core/dx12_context.cpp
  src/core/cpu_avx2_worker.cpp
  src/core/ple.cpp
  src/core/ple_layer.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp
  src/pack/ple_store.cpp
  ${SH_M2_F32} ${SH_M2_Q8} ${SH_M2_Q4} ${SH_M2_Q3} ${SH_M2_SWIGLU}
  ${SH_M2_NORMS} ${SH_M2_HC} ${SH_M2_GDN} ${SH_M2_QSA} ${SH_M2_MOE} ${SH_M3_Q4M4})
tm_dx12_target(n22_pair_probe)
target_compile_options(n22_pair_probe PRIVATE /arch:AVX2)
target_link_libraries(n22_pair_probe PRIVATE bcrypt)

# M4 - .n22 header/TOC guard test (bounds + record-count consistency)
add_executable(n22_toc_guard_test
  src/bench/n22_toc_guard_test.cpp
  src/pack/n22_pack.cpp
  src/pack/n22_stream.cpp)
tm_dx12_target(n22_toc_guard_test)
target_link_libraries(n22_toc_guard_test PRIVATE bcrypt)

# ---------------------------------------------------------------------------
# CTest registration
#
# Labels tell you what a test needs beyond a clone:
#   hermetic  - self-contained: no GPU, no untracked fixtures. CI runs these.
#   local-data- needs tokenizer/ or test_data/ content that is gitignored.
#   gpu       - needs a Navi 22 adapter (dx12_context matches vendor/device id).
#   external  - needs real checkpoint shards passed in by the operator.
#
# GitHub Actions runs: ctest -LE "local-data|external|gpu"
# ---------------------------------------------------------------------------
enable_testing()

# --- hermetic ---------------------------------------------------------------
add_test(NAME n22_ple_index_test
         COMMAND n22_ple_index_test "${CMAKE_SOURCE_DIR}/specs/ple_index_vectors.txt")
set_tests_properties(n22_ple_index_test PROPERTIES
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "hermetic")

add_test(NAME n22_ple_store_test
         COMMAND n22_ple_store_test "${CMAKE_BINARY_DIR}/test_data/verify")
set_tests_properties(n22_ple_store_test PROPERTIES LABELS "hermetic")

add_test(NAME n22_toc_guard_test
         COMMAND n22_toc_guard_test "${CMAKE_BINARY_DIR}/test_data/verify")
set_tests_properties(n22_toc_guard_test PROPERTIES LABELS "hermetic")

# --- needs gitignored tokenizer/ (vocab + merges) ---------------------------
add_test(NAME n22_tok_test
         COMMAND n22_tok_test "${CMAKE_SOURCE_DIR}/specs/tokenizer_vectors.txt")
set_tests_properties(n22_tok_test PROPERTIES
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "local-data")

# --- needs the 132 MB PLE fixture under test_data/ --------------------------
set(TM_PLE_LAYER_FIXTURE "${CMAKE_SOURCE_DIR}/test_data/ple/ple_layer_fixture.bin"
    CACHE FILEPATH "Fixture built by scripts/build_ple_fixture.py")
if(EXISTS "${TM_PLE_LAYER_FIXTURE}")
  add_test(NAME n22_ple_layer_test
           COMMAND n22_ple_layer_test "${TM_PLE_LAYER_FIXTURE}")
  set_tests_properties(n22_ple_layer_test PROPERTIES LABELS "local-data")
else()
  message(STATUS "ctest: n22_ple_layer_test not registered (fixture absent)")
endif()

# --- needs real checkpoint shards ------------------------------------------
set(TM_ST_SHARD "" CACHE FILEPATH "safetensors shard for n22_st_test")
set(TM_ST_TMFX "" CACHE FILEPATH "TMFX oracle fixture for n22_st_test")
if(EXISTS "${TM_ST_SHARD}" AND EXISTS "${TM_ST_TMFX}")
  add_test(NAME n22_st_test COMMAND n22_st_test "${TM_ST_SHARD}" "${TM_ST_TMFX}")
  set_tests_properties(n22_st_test PROPERTIES LABELS "external")
else()
  message(STATUS "ctest: n22_st_test not registered (pass -DTM_ST_SHARD / -DTM_ST_TMFX)")
endif()

# --- needs the GPU (no WARP fallback in dx12_context) -----------------------
add_test(NAME n22_m4_fixes_test COMMAND n22_m4_fixes_test)
set_tests_properties(n22_m4_fixes_test PROPERTIES
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "gpu")

add_test(NAME n22_rollback_test COMMAND n22_rollback_test)
set_tests_properties(n22_rollback_test PROPERTIES
  WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "gpu")
