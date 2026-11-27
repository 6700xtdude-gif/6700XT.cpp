cmake_minimum_required(VERSION 3.25)
project(Taylormade LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DXC_EXE)
  find_program(DXC_EXE dxc REQUIRED)
endif()
message(STATUS "Taylormade: dxc = ${DXC_EXE}")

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
  target_include_directories(${tgt} PRIVATE ${TM_GEN})
  target_compile_definitions(${tgt} PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
  target_compile_options(${tgt} PRIVATE /W4 /permissive- /utf-8 /EHsc)
  target_link_libraries(${tgt} PRIVATE d3d12 dxgi dxguid)
endfunction()

# Shaders
tm_shader(SH_WAVE32  wave_probe32       ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6 -DFORCE_WAVE32=1)
tm_shader(SH_WAVEDEF wave_probe_default ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6)
tm_shader(SH_FILL    fill_u32           ${CMAKE_SOURCE_DIR}/shaders/fill_u32.hlsl   main cs_6_6)
tm_shader(SH_CACHEBW cache_bw           ${CMAKE_SOURCE_DIR}/shaders/cache_bw.hlsl   main cs_6_6)
tm_shader(SH_Q4GEMV  q4_gemv            ${CMAKE_SOURCE_DIR}/shaders/q4_gemv.hlsl    main cs_6_6)

# M1.1 — Device lock, caps, WDDM residency, Wave32 proof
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
else()
  message(STATUS "DirectStorage SDK not staged in packages/DirectStorage; skipping n22_m14_io")
endif()
