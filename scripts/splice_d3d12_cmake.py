"""Replace the D3D12 section of CMakeLists.txt with the new backend's section.

The project keeps one CMakeLists and the D3D12 block is self-contained between two
markers, so a scripted splice keeps the diff reviewable instead of rewriting the
whole file by hand.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
start = "# --- Direct3D 12.1 compute backend"
end = "# --- AMD HIP (ROCm) compute backend"

BLOCK = r'''# --- Direct3D 12 compute backend (Windows/MSVC) ------------------------------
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

      target_compile_definitions(zen_core PUBLIC ZEN_HAS_D3D12=1)
      target_link_libraries(zen_core PUBLIC d3d12 dxgi Version setupapi)
      message(STATUS "Direct3D 12 backend enabled (dxc: ${ZEN_DXC_EXECUTABLE})")

      add_executable(zen_dx_caps tools/dx_caps.cpp)
      target_link_libraries(zen_dx_caps PRIVATE zen_core)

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

'''

text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8-sig")
i = text.find(start)
j = text.find(end)
if i < 0 or j < 0 or j < i:
    raise SystemExit("markers not found")
(ROOT / "CMakeLists.txt").write_text(text[:i] + BLOCK + text[j:], encoding="utf-8")
print("spliced", i, j)
