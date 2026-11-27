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

# tm_shader(<name> <src> <entry> <profile> [extra dxc args...])
# Compiles HLSL -> DXIL and embeds it as a C header (const unsigned char g_<name>[]).
set(TM_SHADER_HEADERS "")
function(tm_shader name src entry profile)
  add_custom_command(
    OUTPUT ${TM_GEN}/${name}.h
    COMMAND ${DXC_EXE} -T ${profile} -E ${entry} -HV 2021 -O3 ${ARGN}
            -Vn g_${name} -Fh ${TM_GEN}/${name}.h ${src}
    DEPENDS ${src}
    COMMENT "dxc ${name} (${profile})"
    VERBATIM)
  set(TM_SHADER_HEADERS ${TM_SHADER_HEADERS} ${TM_GEN}/${name}.h PARENT_SCOPE)
endfunction()

# M1.1 — Wave32 proof shaders (same source, forced vs driver-default wave size)
tm_shader(wave_probe32      ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6 -DFORCE_WAVE32=1)
tm_shader(wave_probe_default ${CMAKE_SOURCE_DIR}/shaders/wave_probe.hlsl main cs_6_6)

add_executable(n22_probe src/probe/main.cpp ${TM_SHADER_HEADERS})
target_include_directories(n22_probe PRIVATE ${TM_GEN})
target_compile_definitions(n22_probe PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(n22_probe PRIVATE /W4 /permissive- /utf-8 /EHsc)
target_link_libraries(n22_probe PRIVATE d3d12 dxgi dxguid)
