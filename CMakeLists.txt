cmake_minimum_required(VERSION 3.21)
project(ZenInfer VERSION 0.4.5 LANGUAGES CXX)

option(ZEN_BUILD_AVX2 "Build AVX2/FMA3 kernels" ON)
option(ZEN_BUILD_BENCH "Build benchmark executable" ON)
option(ZEN_BUILD_SERVER "Build OpenAI-compatible HTTP server" ON)
option(ZEN_BUILD_TESTS "Build test executables" ON)
option(ZEN_BUILD_D3D12 "Build the Direct3D 12.1 compute backend (Windows/MSVC)" OFF)
option(ZEN_BUILD_HIP "Build the AMD HIP (ROCm) compute backend" OFF)
set(ZEN_DXC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dxstuff/dxc-rel/bin/x64" CACHE PATH
    "Directory containing dxc.exe used to compile the backend's shaders")
set(ZEN_D3D12_AGILITY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dxstuff/agility" CACHE PATH
    "DirectX Agility SDK package root (enables D3D12_OPTIONS16 / GPU upload heaps)")
set(ZEN_DSTORAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../dxstuff/directstorage" CACHE PATH
    "DirectStorage package root (native/include + native/lib/x64); enables ZEN_HAS_DSTORAGE")
set(ZEN_HIP_ROCM_DIR "" CACHE PATH "ROCm install root containing bin/hipcc")
set(ZEN_HIP_ARCH "gfx1201" CACHE STRING "AMDGPU target for the HIP kernels")
set(ZEN_GGUF_FIXTURE_1 "" CACHE FILEPATH "Optional real GGUF fixture for runtime CTest")
set(ZEN_GGUF_FIXTURE_2 "" CACHE FILEPATH "Optional second real GGUF fixture for runtime CTest")
# A real MoE GGUF for the expert-cache token parity test (cache on vs off). Left empty
# or pointing at a missing file, that test reports itself skipped instead of passing.
set(ZEN_MOE_CACHE_MODEL "$ENV{ZEN_MOE_CACHE_MODEL}" CACHE FILEPATH
    "GGUF MoE model for the expert-cache parity CTest")
# A real GGUF for the quantised-KV token parity test (turbo3 vs f32 rows). Empty or
# missing, that test reports itself skipped instead of passing.
set(ZEN_KV_QUANT_MODEL "$ENV{ZEN_KV_QUANT_MODEL}" CACHE FILEPATH
    "GGUF model for the TurboQuant KV parity CTest")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

add_library(zen_core STATIC src/cpu_features.cpp src/attention.cpp src/compute_pool.cpp src/diagnostics.cpp src/resource_governor.cpp src/model_ir.cpp src/chat_template.cpp src/execution_planner.cpp src/quant.cpp src/gguf.cpp src/tokenizer.cpp src/expert_cache.cpp src/turbo_kv.cpp kernels/scalar.cpp)
target_include_directories(zen_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(zen_core PUBLIC Threads::Threads)
target_compile_definitions(zen_core PUBLIC ZEN_VERSION="0.4.5-alpha")

if(MSVC)
  target_compile_options(zen_core PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

# --- Direct3D 12 compute backend (Windows/MSVC) ------------------------------
# Shaders compile to DXIL at build time with dxc and are embedded as byte arrays,
# so executables need neither loose .cso files nor dxcompiler.dll.
if(ZEN_BUILD_D3D12)
  if(NOT WIN32)
    message(WARNING "ZEN_BUILD_D3D12 ignored: Direct3D 12 is Windows-only")
  else()
    find_program(ZEN_DXC_EXECUTABLE NAMES dxc dxc.exe
      HINTS "${ZEN_DXC_DIR}" "$ENV{ZEN_DXC_DIR}")
    find_package(Python3 COMPONENTS Interpreter)
    if(NOT ZEN_DXC_EXECUTABLE OR NOT Python3_Interpreter_FOUND)
      message(WARNING "ZEN_BUILD_D3D12 disabled: needs dxc.exe (set ZEN_DXC_DIR) and Python 3")
    else()
      set(ZEN_SHADER_OUT "${CMAKE_CURRENT_BINARY_DIR}/generated")
      file(MAKE_DIRECTORY "${ZEN_SHADER_OUT}")
      set(ZEN_SHADER_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dx")
      set(ZEN_D3D12_SHADER_HEADERS)

      # One entry point per kernel. Every shader targets cs_6_0 so the binary runs
      # on the widest set of D3D12 devices; capability differences are handled by
      # the backend choosing kernels, never by requiring a newer shader model.
      set(ZEN_DX_SHADERS
        "q8_matvec|MatVecQ8|kDxMatVecQ8"
        "q8_matmul|MatMulQ8|kDxMatMulQ8"
        "elementwise|RmsNorm|kDxRmsNorm"
        "elementwise|SiluMul|kDxSiluMul"
        "elementwise|AddN|kDxAddN"
        "elementwise|Scale|kDxScale"
        "rope|Rope|kDxRope"
        "attention|Attention|kDxAttention"
        "kv_store|KvStore|kDxKvStore"
        "kquant|MatMulKQuant|kDxKQuant")

      foreach(spec ${ZEN_DX_SHADERS})
        string(REPLACE "|" ";" parts "${spec}")
        list(GET parts 0 shader)
        list(GET parts 1 entry)
        list(GET parts 2 symbol)
        set(cso "${ZEN_SHADER_OUT}/${symbol}.cso")
        set(header "${ZEN_SHADER_OUT}/${symbol}_cso.h")
        add_custom_command(
          OUTPUT "${header}"
          COMMAND "${ZEN_DXC_EXECUTABLE}" -T cs_6_0 -E ${entry} -O3 -I "${ZEN_SHADER_INCLUDE}"
                  -Fo "${cso}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dx/${shader}.hlsl"
          COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bin2header.py"
                  "${cso}" "${header}" ${symbol}
          DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dx/${shader}.hlsl"
                  "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dx/dx_common.hlsl"
                  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/bin2header.py"
          COMMENT "Compiling D3D12 shader ${shader}:${entry} (cs_6_0)"
          VERBATIM)
        list(APPEND ZEN_D3D12_SHADER_HEADERS "${header}")
      endforeach()

      target_sources(zen_core PRIVATE
        src/backends/d3d12/dx_capabilities.cpp
        src/backends/d3d12/dx_core.cpp
        src/backends/d3d12/d3d12_backend.cpp
        src/backends/d3d12/d3d12_ops.cpp
        src/backends/d3d12/d3d12_prefill.cpp
        src/backends/d3d12/agility_export.cpp
        ${ZEN_D3D12_SHADER_HEADERS})
      target_include_directories(zen_core PRIVATE "${ZEN_SHADER_OUT}")

      add_custom_target(zen_redist_staging ALL
        COMMENT "Staging the Direct3D Agility runtime next to the binaries")
      add_dependencies(zen_core zen_redist_staging)

      # Agility SDK: the newer d3d12.h must win over the Windows SDK's copy, and
      # the matching D3D12Core.dll must sit beside the executables. Without both,
      # the D3D12_OPTIONS16 query silently answers from the inbox runtime and
      # GPU upload heaps (ReBAR) are reported as unsupported.
      if(ZEN_D3D12_AGILITY_DIR AND EXISTS "${ZEN_D3D12_AGILITY_DIR}/build/native/include/d3d12.h")
        target_include_directories(zen_core BEFORE PRIVATE
          "${ZEN_D3D12_AGILITY_DIR}/build/native/include")
        set(ZEN_AGILITY_BIN "${ZEN_D3D12_AGILITY_DIR}/build/native/bin/x64")
        foreach(dll D3D12Core.dll d3d12SDKLayers.dll D3D12StateObjectCompiler.dll)
          if(EXISTS "${ZEN_AGILITY_BIN}/${dll}")
            add_custom_command(TARGET zen_redist_staging POST_BUILD
              COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                      "${ZEN_AGILITY_BIN}/${dll}" "${CMAKE_BINARY_DIR}/${dll}"
              COMMENT "  ${dll} (Agility)")
          endif()
        endforeach()
        message(STATUS "DirectX Agility SDK from ${ZEN_D3D12_AGILITY_DIR}")
      else()
        message(WARNING "Agility SDK not found: the inbox D3D12 runtime will be used and "
                        "GPU upload heaps will report unsupported")
      endif()

      # DirectStorage: the standalone measurements and the expert/weight streamer.
      set(ZEN_DSTORAGE_INC "${ZEN_DSTORAGE_DIR}/native/include")
      set(ZEN_DSTORAGE_LIB "${ZEN_DSTORAGE_DIR}/native/lib/x64/dstorage.lib")
      set(ZEN_DSTORAGE_BIN "${ZEN_DSTORAGE_DIR}/native/bin/x64")
      if(EXISTS "${ZEN_DSTORAGE_INC}/dstorage.h" AND EXISTS "${ZEN_DSTORAGE_LIB}")
        target_include_directories(zen_core PRIVATE "${ZEN_DSTORAGE_INC}")
        target_link_libraries(zen_core PUBLIC "${ZEN_DSTORAGE_LIB}")
        target_compile_definitions(zen_core PUBLIC ZEN_HAS_DSTORAGE=1)
        foreach(dll dstorage.dll dstoragecore.dll)
          if(EXISTS "${ZEN_DSTORAGE_BIN}/${dll}")
            add_custom_command(TARGET zen_redist_staging POST_BUILD
              COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                      "${ZEN_DSTORAGE_BIN}/${dll}" "${CMAKE_BINARY_DIR}/${dll}"
              COMMENT "  ${dll} (DirectStorage)")
          endif()
        endforeach()
        target_sources(zen_core PRIVATE src/backends/d3d12/dstorage_loader.cpp)
        message(STATUS "DirectStorage enabled from ${ZEN_DSTORAGE_DIR}")
      else()
        message(STATUS "DirectStorage package not found at '${ZEN_DSTORAGE_DIR}'; "
                       "ZEN_HAS_DSTORAGE is off")
      endif()

      # <windows.h> min/max macros collide with std::min/std::max in the backend.
      target_compile_definitions(zen_core PUBLIC NOMINMAX ZEN_HAS_D3D12=1)
      target_link_libraries(zen_core PUBLIC d3d12 dxgi Version setupapi)
      message(STATUS "Direct3D 12 backend enabled (dxc: ${ZEN_DXC_EXECUTABLE})")

      add_executable(zen_dx_caps tools/dx_caps.cpp)
      target_link_libraries(zen_dx_caps PRIVATE zen_core)

      add_executable(zen_dx_attn_debug tools/dx_attn_debug.cpp)
      target_link_libraries(zen_dx_attn_debug PRIVATE zen_core)

      add_executable(zen_d3d12_probe tools/d3d12_probe.cpp)
      target_link_libraries(zen_d3d12_probe PRIVATE d3d12 dxgi)

      add_executable(zen_d3d12_agility_probe tools/d3d12_agility_probe.cpp)
      target_link_libraries(zen_d3d12_agility_probe PRIVATE zen_core)

      add_executable(zen_d3d12_parity tools/d3d12_parity.cpp)
      target_link_libraries(zen_d3d12_parity PRIVATE zen_core)

      add_executable(zen_d3d12_state_probe tools/d3d12_state_probe.cpp)
      target_link_libraries(zen_d3d12_state_probe PRIVATE zen_core)

      add_executable(zen_d3d12_lmhead_after_gemm tools/d3d12_lmhead_after_gemm.cpp)
      target_link_libraries(zen_d3d12_lmhead_after_gemm PRIVATE zen_core)

      add_executable(zen_d3d12_prefill_repro tools/d3d12_prefill_repro.cpp)
      target_link_libraries(zen_d3d12_prefill_repro PRIVATE zen_core)

      add_executable(zen_d3d12_gemm_parity tools/d3d12_gemm_parity.cpp)
      target_link_libraries(zen_d3d12_gemm_parity PRIVATE zen_core)

      add_executable(zen_d3d12_kquant_parity tools/d3d12_kquant_parity.cpp)
      target_link_libraries(zen_d3d12_kquant_parity PRIVATE zen_core)

      add_executable(zen_d3d12_kv_lifecycle tools/d3d12_kv_lifecycle.cpp)
      target_link_libraries(zen_d3d12_kv_lifecycle PRIVATE zen_core)

      add_executable(zen_d3d12_addn_parity tools/d3d12_addn_parity.cpp)
      target_link_libraries(zen_d3d12_addn_parity PRIVATE zen_core)

      add_executable(zen_d3d12_rms_silu_parity tools/d3d12_rms_silu_parity.cpp)
      target_link_libraries(zen_d3d12_rms_silu_parity PRIVATE zen_core)

      add_executable(zen_d3d12_rope_parity tools/d3d12_rope_parity.cpp)
      target_link_libraries(zen_d3d12_rope_parity PRIVATE zen_core)

      add_executable(zen_d3d12_attn_parity tools/d3d12_attn_parity.cpp)
      target_link_libraries(zen_d3d12_attn_parity PRIVATE zen_core)

      add_executable(zen_d3d12_flash_parity tools/d3d12_flash_parity.cpp)
      target_link_libraries(zen_d3d12_flash_parity PRIVATE zen_core)

      add_executable(zen_d3d12_metrics tools/d3d12_metrics.cpp)
      target_link_libraries(zen_d3d12_metrics PRIVATE zen_model_adapters)

      add_executable(zen_d3d12_lmhead_bench tools/d3d12_lmhead_bench.cpp)
      target_link_libraries(zen_d3d12_lmhead_bench PRIVATE zen_core)

      add_executable(zen_d3d12_determinism tools/d3d12_determinism.cpp)
      target_link_libraries(zen_d3d12_determinism PRIVATE zen_model_adapters)

      add_executable(zen_d3d12_gemm_bench tools/d3d12_gemm_bench.cpp)
      target_link_libraries(zen_d3d12_gemm_bench PRIVATE zen_core)

      add_executable(zen_d3d12_gemv_batch_bench tools/d3d12_gemv_batch_bench.cpp)
      target_link_libraries(zen_d3d12_gemv_batch_bench PRIVATE zen_core)

      add_executable(zen_d3d12_rope_prefill_bench tools/d3d12_rope_prefill_bench.cpp)
      target_link_libraries(zen_d3d12_rope_prefill_bench PRIVATE zen_core)

      add_executable(zen_d3d12_dp4a_parity tools/d3d12_dp4a_parity.cpp)
      target_link_libraries(zen_d3d12_dp4a_parity PRIVATE zen_core)

      add_executable(zen_sherlock tools/zen_sherlock.cpp)
      target_link_libraries(zen_sherlock PRIVATE zen_model_adapters)

      if(ZEN_BUILD_TESTS)
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
          add_test(NAME zen_agility_missing_runtime
                   COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:zen_d3d12_agility_probe>
                           -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/agility_missing_runtime.cmake)
          set_tests_properties(zen_agility_missing_runtime PROPERTIES
            LABELS "d3d12;packaging" TIMEOUT 150 SKIP_RETURN_CODE 77)
        endif()
        foreach(spec
            "zen_d3d12_gemv_parity|zen_d3d12_parity|d3d12;quant"
            "zen_d3d12_gemm_parity|zen_d3d12_gemm_parity|d3d12;quant"
            "zen_d3d12_kquant_parity|zen_d3d12_kquant_parity|d3d12;quant"
            "zen_d3d12_kv_lifecycle|zen_d3d12_kv_lifecycle|d3d12;kv-cache"
            "zen_d3d12_addn_parity|zen_d3d12_addn_parity|d3d12;quant"
            "zen_d3d12_rope_parity|zen_d3d12_rope_parity|d3d12;rope"
            "zen_d3d12_attn_parity|zen_d3d12_attn_parity|d3d12;attention"
            "zen_d3d12_flash_parity|zen_d3d12_flash_parity|d3d12;attention"
            "zen_d3d12_rms_silu_parity|zen_d3d12_rms_silu_parity|d3d12;elementwise")
          string(REPLACE "|" ";" parts "${spec}")
          list(GET parts 0 name)
          list(GET parts 1 target)
          list(GET parts 2 labels)
          add_test(NAME ${name} COMMAND ${target})
          set_tests_properties(${name} PROPERTIES LABELS "${labels}" TIMEOUT 180
            ENVIRONMENT "ZEN_BACKEND=d3d12" SKIP_RETURN_CODE 77)
        endforeach()
      endif()
    endif()
  endif()
endif()

# --- AMD HIP (ROCm) compute backend -----------------------------------------
# The whole backend, host logic and device kernels, is compiled by hipcc into one
# external object. CMake's Windows-Clang guard refuses to mix Clang (which HIP
# requires) with MSVC anywhere else in the same configuration, so hipcc is driven
# as a custom command - the same shape the D3D12 backend uses for dxc - and the
# resulting COFF object is linked into zen_core alongside the MSVC objects.
if(ZEN_BUILD_HIP)
  find_program(ZEN_HIPCC_EXECUTABLE NAMES hipcc hipcc.exe
    HINTS "${ZEN_HIP_ROCM_DIR}/bin" "$ENV{ZEN_HIP_ROCM_DIR}/bin")
  if(NOT ZEN_HIPCC_EXECUTABLE)
    message(WARNING "ZEN_BUILD_HIP disabled: hipcc not found (set ZEN_HIP_ROCM_DIR)")
  else()
    get_filename_component(ZEN_HIP_BIN "${ZEN_HIPCC_EXECUTABLE}" DIRECTORY)
    get_filename_component(ZEN_HIP_ROOT "${ZEN_HIP_BIN}" DIRECTORY)
    set(ZEN_HIP_GEN "${CMAKE_CURRENT_BINARY_DIR}/generated")
    file(MAKE_DIRECTORY "${ZEN_HIP_GEN}")
    set(ZEN_HIP_OBJ "${ZEN_HIP_GEN}/hip_backend.obj")

    add_custom_command(
      OUTPUT "${ZEN_HIP_OBJ}"
      # -fms-runtime-lib=dll selects /MD so the object's RuntimeLibrary guard
      # matches the MSVC translation units in the same archive; hipcc otherwise
      # defaults to the static CRT and the link fails LNK2038.
      COMMAND "${ZEN_HIPCC_EXECUTABLE}" --offload-arch=${ZEN_HIP_ARCH} -O3
              -fms-runtime-lib=dll
              -I"${CMAKE_CURRENT_SOURCE_DIR}/include"
              -c "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/hip/hip_backend.hip"
              -o "${ZEN_HIP_OBJ}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/backends/hip/hip_backend.hip"
              "${CMAKE_CURRENT_SOURCE_DIR}/include/zen/hip_backend.h"
      COMMENT "HIP-compiling hip_backend.hip for ${ZEN_HIP_ARCH}"
      VERBATIM)

    target_sources(zen_core PRIVATE "${ZEN_HIP_OBJ}")
    set_source_files_properties("${ZEN_HIP_OBJ}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
    target_compile_definitions(zen_core PUBLIC ZEN_HAS_HIP=1)
    # The MSVC toolchain in this project links the shared CRT, so every target
    # here must agree with the /MD object hipcc now emits.
    set_property(TARGET zen_core PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    target_link_libraries(zen_core PUBLIC "${ZEN_HIP_ROOT}/lib/amdhip64.lib")
    message(STATUS "HIP backend enabled (hipcc: ${ZEN_HIPCC_EXECUTABLE}, arch ${ZEN_HIP_ARCH})")

    add_executable(zen_hip_parity tools/hip_parity.cpp)
    target_link_libraries(zen_hip_parity PRIVATE zen_core)

    add_executable(zen_hip_gemm_parity tools/hip_gemm_parity.cpp)
    target_link_libraries(zen_hip_gemm_parity PRIVATE zen_core)

    if(ZEN_BUILD_TESTS)
      # Both harnesses exit 77 when no HIP device is available, and SKIP_RETURN_CODE
      # turns that into ctest "Skipped" rather than a green PASS, so a machine
      # without the hardware cannot report this suite as verified.
      add_test(NAME zen_hip_gemv_parity COMMAND zen_hip_parity)
      set_tests_properties(zen_hip_gemv_parity PROPERTIES
        LABELS "hip;quant" TIMEOUT 120
        ENVIRONMENT "ZEN_BACKEND=hip"
        SKIP_RETURN_CODE 77)

      add_test(NAME zen_hip_gemm_parity COMMAND zen_hip_gemm_parity)
      set_tests_properties(zen_hip_gemm_parity PROPERTIES
        LABELS "hip;quant" TIMEOUT 120
        ENVIRONMENT "ZEN_BACKEND=hip;ZEN_HIP_GEMM_EXPERIMENTAL=1"
        SKIP_RETURN_CODE 77)
    endif()
  endif()
endif()

add_library(zen_model_adapters STATIC
  src/adapters/dense_transformer_adapter.cpp
  src/adapters/dense_transformer_runtime.cpp)
target_include_directories(zen_model_adapters PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(zen_model_adapters PUBLIC zen_core)
if(MSVC)
  target_compile_options(zen_model_adapters PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_model_adapters PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

if(ZEN_BUILD_AVX2)
  add_library(zen_avx2 STATIC kernels/avx2.cpp)
  target_include_directories(zen_avx2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(zen_core PUBLIC ZEN_HAS_AVX2_KERNELS=1)
  target_link_libraries(zen_core PUBLIC zen_avx2)
  if(MSVC)
    target_compile_options(zen_avx2 PRIVATE /O2 /W4 /arch:AVX2 /permissive- /EHsc)
  else()
    target_compile_options(zen_avx2 PRIVATE -O3 -mavx2 -mfma -Wall -Wextra -Wpedantic)
  endif()
endif()



if(ZEN_BUILD_BENCH)
  add_executable(zen_cpu_quant_sweep_bench tools/cpu_quant_sweep_bench.cpp)
  target_link_libraries(zen_cpu_quant_sweep_bench PRIVATE zen_core)
  add_executable(zen_kquant_gemv_bench tools/kquant_gemv_bench.cpp)
  target_link_libraries(zen_kquant_gemv_bench PRIVATE zen_core)
  add_executable(zen_bench bench/main.cpp)
  target_link_libraries(zen_bench PRIVATE zen_core)
  if(ZEN_BUILD_AVX2)
    target_link_libraries(zen_bench PRIVATE zen_avx2)
  endif()
  if(MSVC)
    target_compile_options(zen_bench PRIVATE /O2 /W4 /permissive- /EHsc)
  else()
    target_compile_options(zen_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
  endif()
endif()

add_executable(zen_rms_bench tools/rms_bench.cpp)
target_link_libraries(zen_rms_bench PRIVATE zen_core)
if(ZEN_BUILD_AVX2)
  target_link_libraries(zen_rms_bench PRIVATE zen_avx2)
endif()
if(MSVC)
  target_compile_options(zen_rms_bench PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_rms_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

add_executable(zen_q8_kblk_bench tools/q8_kblk_bench.cpp)
target_link_libraries(zen_q8_kblk_bench PRIVATE zen_core)
if(ZEN_BUILD_AVX2)
  target_link_libraries(zen_q8_kblk_bench PRIVATE zen_avx2)
endif()
if(MSVC)
  target_compile_options(zen_q8_kblk_bench PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_q8_kblk_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

add_executable(zen_q8_shapes_bench tools/q8_shapes_bench.cpp)
target_link_libraries(zen_q8_shapes_bench PRIVATE zen_core)
if(ZEN_BUILD_AVX2)
  target_link_libraries(zen_q8_shapes_bench PRIVATE zen_avx2)
endif()
if(MSVC)
  target_compile_options(zen_q8_shapes_bench PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_q8_shapes_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

add_executable(zen_nonq8_fast_bench tools/nonq8_fast_bench.cpp)
target_link_libraries(zen_nonq8_fast_bench PRIVATE zen_core)
if(ZEN_BUILD_AVX2)
  target_link_libraries(zen_nonq8_fast_bench PRIVATE zen_avx2)
endif()
if(MSVC)
  target_compile_options(zen_nonq8_fast_bench PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_nonq8_fast_bench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

add_executable(zen_model_inspect tools/model_inspect.cpp)
target_link_libraries(zen_model_inspect PRIVATE zen_core)
add_executable(zen_mxfp4_probe tools/mxfp4_probe.cpp)
target_link_libraries(zen_mxfp4_probe PRIVATE zen_core)

add_executable(zen_tensor_check tools/tensor_check.cpp)
target_link_libraries(zen_tensor_check PRIVATE zen_core)
add_executable(zen_tokenizer_export tools/tokenizer_export.cpp)
target_link_libraries(zen_tokenizer_export PRIVATE zen_core)

add_executable(zen_generate_ids tools/generate_ids.cpp)
target_link_libraries(zen_generate_ids PRIVATE zen_model_adapters)
# Loads one model twice in a single process and compares the generated ids: exercises the
# weight-residency invalidation on reload/unload (see tools/reload_check.cpp).
add_executable(zen_reload_check tools/reload_check.cpp)
target_link_libraries(zen_reload_check PRIVATE zen_model_adapters)

add_executable(zen_speculative_timing tools/speculative_timing.cpp)
target_link_libraries(zen_speculative_timing PRIVATE zen_model_adapters)

add_executable(zen_parity_export tools/parity_export.cpp)
target_link_libraries(zen_parity_export PRIVATE zen_core)
add_executable(zen_parity_probe tools/parity_probe.cpp)
target_link_libraries(zen_parity_probe PRIVATE zen_model_adapters)
add_executable(zen_decode_parity_dump tools/decode_parity_dump.cpp)
target_link_libraries(zen_decode_parity_dump PRIVATE zen_model_adapters)

# Deterministic architecture-kernel micro-models. These are not production GGUF runtimes.
add_executable(zen_turbo_kv_selftest tools/turbo_kv_selftest.cpp)
target_link_libraries(zen_turbo_kv_selftest PRIVATE zen_core)

add_executable(zen_arch_microbench tools/architecture_microbench.cpp)
if(MSVC)
  target_compile_options(zen_arch_microbench PRIVATE /O2 /W4 /permissive- /EHsc)
else()
  target_compile_options(zen_arch_microbench PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

if(ZEN_BUILD_TESTS)
  enable_testing()
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    set(ZEN_QWEN2_SYNTHETIC "${CMAKE_CURRENT_BINARY_DIR}/qwen2-dense-tiny.gguf")
    add_custom_command(OUTPUT "${ZEN_QWEN2_SYNTHETIC}"
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_qwen2_synthetic.py" "${ZEN_QWEN2_SYNTHETIC}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_qwen2_synthetic.py"
      COMMENT "Generating deterministic Qwen2 synthetic fixture" VERBATIM)
    add_custom_target(zen_test_synthetic_fixture ALL DEPENDS "${ZEN_QWEN2_SYNTHETIC}")
  else()
    # Preserve a failing test rather than silently dropping runtime coverage.
    set(ZEN_QWEN2_SYNTHETIC "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/qwen2-dense-tiny.gguf")
  endif()
  add_executable(zen_expert_cache_tests tests/expert_cache_tests.cpp)
  target_link_libraries(zen_expert_cache_tests PRIVATE zen_core)
  add_test(NAME zen_expert_cache_tests COMMAND zen_expert_cache_tests)
  set_tests_properties(zen_expert_cache_tests PROPERTIES LABELS "expert-cache" TIMEOUT 120)

  add_executable(zen_core_tests tests/core_tests.cpp)
  target_link_libraries(zen_core_tests PRIVATE zen_model_adapters)
  add_test(NAME zen_core_tests COMMAND zen_core_tests)
  # Coverage builds with atomic profile counters can be much slower on shared
  # CI runners; retain a bounded timeout without killing valid coverage runs.
  # These are CPU-reference assertions (exact Q8_0 GEMV/GEMV-batch parity), so the
  # D3D12 build's backend auto-opt-in must not route them to the device kernel:
  # pin the backend off, exactly as the d3d12_* parity suites pin it on.
  set_tests_properties(zen_core_tests PROPERTIES TIMEOUT 600 ENVIRONMENT "ZEN_BACKEND=cpu")
  if(ZEN_BUILD_D3D12)
    add_test(NAME zen_core_tests_d3d12 COMMAND zen_core_tests)
    set_tests_properties(zen_core_tests_d3d12 PROPERTIES
      LABELS "d3d12;quant;parity" TIMEOUT 600
      ENVIRONMENT "ZEN_BACKEND=d3d12;ZEN_D3D12_GEMM_I8=0"
      SKIP_RETURN_CODE 77)
  endif()
  add_executable(zen_q35_incremental_tests tests/q35_incremental_tests.cpp)
  target_link_libraries(zen_q35_incremental_tests PRIVATE zen_model_adapters)
  add_executable(zen_q8_1_layout_tests tests/q8_1_layout_tests.cpp)
  target_link_libraries(zen_q8_1_layout_tests PRIVATE zen_core)
  add_test(NAME zen_q8_1_layout_tests COMMAND zen_q8_1_layout_tests)
  set_tests_properties(zen_q8_1_layout_tests PROPERTIES LABELS "quant;gguf;security;independent" TIMEOUT 120)
  add_executable(zen_new_quant_simd_tests tests/new_quant_simd_tests.cpp)
  target_link_libraries(zen_new_quant_simd_tests PRIVATE zen_core)
  add_test(NAME zen_new_quant_simd_tests COMMAND zen_new_quant_simd_tests)
  set_tests_properties(zen_new_quant_simd_tests PROPERTIES LABELS "quant;independent;cpu;parity" TIMEOUT 120)
  add_executable(zen_new_quant_tests tests/new_quant_tests.cpp)
  target_link_libraries(zen_new_quant_tests PRIVATE zen_core)
  add_test(NAME zen_new_quant_tests COMMAND zen_new_quant_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/new_quant_ggml.bin")
  set_tests_properties(zen_new_quant_tests PROPERTIES LABELS "quant;independent;gguf;cpu" TIMEOUT 120)
  add_executable(zen_cpu_quant_sweep_tests tests/cpu_quant_sweep_tests.cpp)
  target_link_libraries(zen_cpu_quant_sweep_tests PRIVATE zen_core)
  add_test(NAME zen_cpu_quant_sweep_tests COMMAND zen_cpu_quant_sweep_tests)
  # CPU sweep by name and by intent: the D3D12 build must not hand these Q8_0
  # GEMMs to the integer device kernel, which has different (documented) precision.
  set_tests_properties(zen_cpu_quant_sweep_tests PROPERTIES LABELS "quant;parity;cpu" TIMEOUT 120 ENVIRONMENT "ZEN_BACKEND=cpu")
  add_executable(zen_q3k_cpu_tests tests/q3k_cpu_tests.cpp)
  target_link_libraries(zen_q3k_cpu_tests PRIVATE zen_core)
  add_test(NAME zen_q3k_cpu_tests COMMAND zen_q3k_cpu_tests)
  set_tests_properties(zen_q3k_cpu_tests PROPERTIES LABELS "quant;parity;q3_k" TIMEOUT 120)
  add_executable(zen_tq2_cpu_tests tests/tq2_cpu_tests.cpp)
  target_link_libraries(zen_tq2_cpu_tests PRIVATE zen_core)
  add_test(NAME zen_tq2_cpu_tests COMMAND zen_tq2_cpu_tests)
  set_tests_properties(zen_tq2_cpu_tests PROPERTIES LABELS "quant;parity;tq2" TIMEOUT 120)
  add_executable(zen_q5k_gemm_tests tests/q5k_gemm_tests.cpp)
  target_link_libraries(zen_q5k_gemm_tests PRIVATE zen_core)
  add_test(NAME zen_q5k_gemm_tests COMMAND zen_q5k_gemm_tests)
  set_tests_properties(zen_q5k_gemm_tests PROPERTIES LABELS "quant;parity;q5_k" TIMEOUT 120)
  add_executable(zen_q6k_gemm_tests tests/q6k_gemm_tests.cpp)
  target_link_libraries(zen_q6k_gemm_tests PRIVATE zen_core)
  add_test(NAME zen_q6k_gemm_tests COMMAND zen_q6k_gemm_tests)
  set_tests_properties(zen_q6k_gemm_tests PROPERTIES LABELS "quant;parity;q6_k" TIMEOUT 120)
  # Independent differential check: the C++ decoders vs the Python reference
  # (iq_reference.py) over randomly generated Q8_K/TQ/IQ blocks and their GEMV.
  add_executable(zen_iq_check tests/iq_check.cpp)
  target_link_libraries(zen_iq_check PRIVATE zen_core)
  add_test(NAME zen_iq_check COMMAND zen_iq_check "${CMAKE_CURRENT_BINARY_DIR}/iq_ref.bin")
  set_tests_properties(zen_iq_check PROPERTIES LABELS "quant;independent;differential" TIMEOUT 120 DEPENDS zen_iq_ref)
  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/iq_ref.bin"
    COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/iq_reference.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/iq_tables.h"
            "${CMAKE_CURRENT_BINARY_DIR}/iq_ref.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ptq1_0_prism.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/iq2_xxs_ggml.bin"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/ptq1_0_prism.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/iq2_xxs_ggml.bin"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/iq_reference.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/iq_tables.h"
    COMMENT "Generating independent IQ decoder reference vectors (Python)")
  add_custom_target(zen_iq_ref DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/iq_ref.bin")
  add_dependencies(zen_iq_check zen_iq_ref)
  # Standalone structured GGUF fuzz harness: 4096 LCG cases plus the
  # security-review regression corpus. No crash/hang may occur.
  add_executable(zen_fuzz_gguf tests/fuzz_gguf.cpp)
  target_compile_definitions(zen_fuzz_gguf PRIVATE ZINFUZZ_STANDALONE=1)
  target_link_libraries(zen_fuzz_gguf PRIVATE zen_core)
  add_test(NAME zen_fuzz_gguf COMMAND zen_fuzz_gguf)
  set_tests_properties(zen_fuzz_gguf PROPERTIES LABELS "security;fuzz;gguf" TIMEOUT 300)
  if(Python3_Interpreter_FOUND)
    add_test(NAME zen_invalid_model COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen_invalid_model.py $<TARGET_FILE:zen_parity_probe>)
    set_tests_properties(zen_invalid_model PROPERTIES LABELS "runtime;security;gguf" TIMEOUT 60)
    execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy" RESULT_VARIABLE ZEN_NUMPY_IMPORT_RESULT OUTPUT_QUIET ERROR_QUIET)
    if(ZEN_NUMPY_IMPORT_RESULT EQUAL 0)
      add_test(NAME zen_q35_incremental COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/q35_incremental.py $<TARGET_FILE:zen_q35_incremental_tests> $<TARGET_FILE:zen_parity_probe>)
      set_tests_properties(zen_q35_incremental PROPERTIES LABELS "runtime;parity;qwen35;cpu" TIMEOUT 300)
      add_test(NAME zen_new_quant_runtime COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/new_quant_runtime.py $<TARGET_FILE:zen_parity_probe>)
      set_tests_properties(zen_new_quant_runtime PROPERTIES LABELS "quant;runtime;gguf;cpu" TIMEOUT 300)
      add_test(NAME zen_qwen2_numpy_parity COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/qwen2_numpy_parity.py $<TARGET_FILE_DIR:zen_parity_probe> ${ZEN_QWEN2_SYNTHETIC} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/numpy_reference.py --prompt-ids 1,11,51,30,25,17,42,99 --length-ladder)
      set_tests_properties(zen_qwen2_numpy_parity PROPERTIES LABELS "parity;independent;numpy;qwen2" TIMEOUT 180)
      # Qwen3.5-hybrid (Bonsai 2) fixture: PTQ1_0 blocks, the prism.hadamard.*
      # contract with folded weights, gated delta net + full attention. Two
      # fixtures are generated on the fly (PTQ1_0 and F32 weights) and the
      # runtime logits are diffed against the independent reference in
      # tests/make_bonsai2_fixture.py.
      add_test(NAME zen_bonsai2_hybrid_parity COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/bonsai2_parity.py $<TARGET_FILE_DIR:zen_parity_probe> --generator ${CMAKE_CURRENT_SOURCE_DIR}/tests/make_bonsai2_fixture.py --numeric)
      set_tests_properties(zen_bonsai2_hybrid_parity PROPERTIES LABELS "parity;independent;numpy;qwen35;bonsai" TIMEOUT 300)
    elseif(NOT ZEN_SKIP_PARITY_GUARD)
      # Previous behaviour silently dropped the independent-parity tests when
      # NumPy was not importable, so a green CTest run did not necessarily mean
      # the parity evidence had actually been produced. Register a guard test
      # that fails loudly instead (configure with -DZEN_SKIP_PARITY_GUARD=ON to
      # opt out on minimal environments).
      message(WARNING "NumPy is not importable by ${Python3_EXECUTABLE}: the qwen2/bonsai2 parity tests would be skipped. The zen_parity_prerequisites guard test will FAIL ctest until NumPy is installed (pip install numpy) or -DZEN_SKIP_PARITY_GUARD=ON is set.")
      add_test(NAME zen_parity_prerequisites
        COMMAND ${CMAKE_COMMAND} -E echo
          "FAIL: qwen2/bonsai2 parity tests require NumPy (pip install numpy); rerun cmake with -DZEN_SKIP_PARITY_GUARD=ON to skip this guard")
      set_tests_properties(zen_parity_prerequisites PROPERTIES LABELS "parity;guard")
    endif()
    # Repository governance guard was previously shipped but never executed by
    # any automated gate; run it as a test so stale status language breaks CI.
    add_test(NAME zen_governance_check COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/.zeninfer-governance-check.py")
    set_tests_properties(zen_governance_check PROPERTIES LABELS "governance;docs" TIMEOUT 60)
  endif()
  add_test(NAME zen_turbo_kv_selftest COMMAND zen_turbo_kv_selftest)
  set_tests_properties(zen_turbo_kv_selftest PROPERTIES LABELS "kv;quant;correctness" TIMEOUT 60)
  add_test(NAME zen_arch_micro_models COMMAND zen_arch_microbench
    "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/qwen3-moe-tiny.zenmodel"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/bitnet-tiny.zenmodel"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/bonsai-ternary-tiny.zenmodel"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/qwen2-dense-tiny.zenmodel"
    "${CMAKE_CURRENT_SOURCE_DIR}/models/synthetic/qwen3-dense-tiny.zenmodel")
  set_tests_properties(zen_arch_micro_models PROPERTIES LABELS "architecture;micro-model;correctness" TIMEOUT 60)
  if(ZEN_BUILD_BENCH)
    add_test(NAME zen_bench_parity COMMAND zen_bench 1)
    set_tests_properties(zen_bench_parity PROPERTIES LABELS "numerical;benchmark" TIMEOUT 180 ENVIRONMENT "ZEN_PERF_MIN_SPEEDUP=1.05;ZEN_BENCH_QUICK=1")
  endif()
  add_executable(zen_runtime_tests tests/runtime_tests.cpp)
  target_link_libraries(zen_runtime_tests PRIVATE zen_model_adapters)
  if(TARGET zen_test_synthetic_fixture)
    add_dependencies(zen_runtime_tests zen_test_synthetic_fixture)
  endif()

  add_executable(zen_trace_test tests/zen_trace_test.cpp)
  target_link_libraries(zen_trace_test PRIVATE zen_model_adapters)
  add_test(NAME zen_runtime_qwen2_synthetic COMMAND zen_runtime_tests "${ZEN_QWEN2_SYNTHETIC}")
  set_tests_properties(zen_runtime_qwen2_synthetic PROPERTIES LABELS "runtime;gguf;synthetic;qwen2" TIMEOUT 180)
  # The same model loaded twice in one process must produce the same tokens. ZEN_BACKEND
  # makes the runtime use the D3D12 path when the machine has it, which is where the
  # weight residency lives; without it the check still covers the reload bookkeeping.
  # Expert cache: the ring only moves bytes, so a cached decode must produce the same
  # token ids as the mmap path. Skips (77) unless ZEN_MOE_CACHE_MODEL names a real MoE
  # GGUF; the script also demands non-zero ring hits, so an inert cache cannot pass.
  if(TARGET zen_generate_ids AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
    add_test(NAME zen_moe_expert_cache_parity
             COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:zen_generate_ids>
                     "-DMODEL=${ZEN_MOE_CACHE_MODEL}"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/moe_expert_cache_parity.cmake)
    set_tests_properties(zen_moe_expert_cache_parity PROPERTIES
      LABELS "runtime;gguf;moe;parity" TIMEOUT 300 SKIP_RETURN_CODE 77)
  endif()
  # Quantised host KV: ZEN_KV_QUANT=turbo3 packs the f32 rows to 3-bit keys and
  # 4-bit values, so its ids may only differ from the f32 baseline at a step where
  # the quantised run saw a near-tie (documented in the script). Skips (77) unless
  # ZEN_KV_QUANT_MODEL names a real GGUF.
  if(TARGET zen_generate_ids AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.29)
    add_test(NAME zen_kv_quant_parity
             COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:zen_generate_ids>
                     "-DMODEL=${ZEN_KV_QUANT_MODEL}"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/kv_quant_parity.cmake)
    set_tests_properties(zen_kv_quant_parity PROPERTIES
      LABELS "runtime;gguf;kv;quant;parity" TIMEOUT 900 SKIP_RETURN_CODE 77)
  endif()
  if(TARGET zen_reload_check)
    add_test(NAME zen_reload_same_model
             COMMAND zen_reload_check "${ZEN_QWEN2_SYNTHETIC}" --prompt-ids 1,2,3,4 --max-new 4)
    set_tests_properties(zen_reload_same_model PROPERTIES
      LABELS "runtime;gguf;d3d12;reload" TIMEOUT 180
      ENVIRONMENT "ZEN_BACKEND=d3d12;ZEN_D3D12=1;ZEN_D3D12_TRACE=1")
  endif()
  if(ZEN_GGUF_FIXTURE_1 AND ZEN_GGUF_FIXTURE_2)
    add_test(NAME zen_runtime_fixture_1 COMMAND zen_runtime_tests "${ZEN_GGUF_FIXTURE_1}" "${ZEN_GGUF_FIXTURE_2}")
    add_test(NAME zen_runtime_fixture_2 COMMAND zen_runtime_tests "${ZEN_GGUF_FIXTURE_2}" "${ZEN_GGUF_FIXTURE_1}")
    set_tests_properties(zen_runtime_fixture_1 zen_runtime_fixture_2 PROPERTIES LABELS "runtime;gguf;speculative" TIMEOUT 180)
  elseif(ZEN_GGUF_FIXTURE_1)
    add_test(NAME zen_runtime_fixture_1 COMMAND zen_runtime_tests "${ZEN_GGUF_FIXTURE_1}")
    set_tests_properties(zen_runtime_fixture_1 PROPERTIES LABELS "runtime;gguf" TIMEOUT 180)
  elseif(ZEN_GGUF_FIXTURE_2)
    add_test(NAME zen_runtime_fixture_2 COMMAND zen_runtime_tests "${ZEN_GGUF_FIXTURE_2}")
    set_tests_properties(zen_runtime_fixture_2 PROPERTIES LABELS "runtime;gguf" TIMEOUT 180)
  endif()
endif()

if(ZEN_BUILD_SERVER)
  add_library(zen_http STATIC src/openai_server.cpp src/model_backend.cpp src/chat_compaction.cpp)
  target_include_directories(zen_http PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(zen_http PUBLIC zen_core zen_model_adapters)
  if(ZEN_BUILD_AVX2)
    target_link_libraries(zen_http PUBLIC zen_avx2)
  endif()
  if(WIN32)
    target_link_libraries(zen_http PUBLIC ws2_32)
  endif()
  add_executable(zen_server server/main.cpp)
  target_link_libraries(zen_server PRIVATE zen_http)
  if(MSVC)
    target_compile_options(zen_http PRIVATE /O2 /W4 /permissive- /EHsc)
    target_compile_options(zen_server PRIVATE /O2 /W4 /permissive- /EHsc)
  else()
    target_compile_options(zen_http PRIVATE -O2 -Wall -Wextra -Wpedantic)
    target_compile_options(zen_server PRIVATE -O2 -Wall -Wextra -Wpedantic)
  endif()
endif()

if(ZEN_BUILD_TESTS AND ZEN_BUILD_SERVER)
  add_executable(zen_chat_compaction_tests tests/chat_compaction_tests.cpp)
  target_link_libraries(zen_chat_compaction_tests PRIVATE zen_http)
  add_test(NAME zen_chat_compaction_tests COMMAND zen_chat_compaction_tests)
  set_tests_properties(zen_chat_compaction_tests PROPERTIES LABELS "chat;compaction" TIMEOUT 30)
  add_executable(zen_mock_server tests/mock_backend_server.cpp)
  target_include_directories(zen_mock_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(zen_mock_server PRIVATE zen_core zen_http)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    if(TARGET zen_test_synthetic_fixture)
      add_dependencies(zen_server zen_test_synthetic_fixture)
      add_test(NAME zen_http_model_smoke COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_model_smoke.py $<TARGET_FILE:zen_server> "${ZEN_QWEN2_SYNTHETIC}")
      set_tests_properties(zen_http_model_smoke PROPERTIES LABELS "http;integration;runtime;synthetic" TIMEOUT 60)
    endif()
    add_test(NAME zen_http_api_smoke COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/http_api_smoke.py $<TARGET_FILE:zen_mock_server>)
    set_tests_properties(zen_http_api_smoke PROPERTIES LABELS "http;integration" TIMEOUT 30)
  endif()
  if(MSVC)
    target_compile_options(zen_mock_server PRIVATE /O2 /W4 /permissive- /EHsc)
  else()
    target_compile_options(zen_mock_server PRIVATE -O2 -Wall -Wextra -Wpedantic)
  endif()
endif()
