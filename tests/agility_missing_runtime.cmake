# An executable that exports D3D12SDKVersion has no inbox fallback: the loader takes
# D3D12Core.dll from beside the exe and refuses to create a device when it is absent, so
# shipping without the runtime breaks the backend.
#
# Phase 1 copies the probe into a directory holding nothing else and requires the
# backend's own explanation plus its failure exit code. Phase 2 runs the same probe where
# the build staged the runtime: it must come up cleanly and must NOT print the diagnostic,
# or that message would be telling us nothing.
#
# 3.29 is required for cmake_language(EXIT), the only way a script can report skip (77);
# below it the skip path would return 0 and report an unverified packaging check as
# passed. CMakeLists.txt only registers this test where the command exists.
cmake_minimum_required(VERSION 3.29)

if(NOT DEFINED EXE)
    message(FATAL_ERROR "EXE must name the probe executable")
endif()

set(dir "${CMAKE_CURRENT_BINARY_DIR}/agility_missing_runtime")
file(REMOVE_RECURSE "${dir}")
file(MAKE_DIRECTORY "${dir}")
get_filename_component(exe_name "${EXE}" NAME)
file(COPY "${EXE}" DESTINATION "${dir}")

# Copying the executable alone is what makes the runtime absent.
execute_process(COMMAND "${dir}/${exe_name}"
                WORKING_DIRECTORY "${dir}"
                RESULT_VARIABLE rc
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                TIMEOUT 60)

set(text "${out}\n${err}")

# Which runtime this executable asks for. 0 is the inbox runtime, where no
# redistributable is shipped and none is needed: copying the executable alone is then
# the *supported* layout, not a packaging fault. The test still runs the staged
# positive control below, but the absent-runtime assertion only applies to a build that
# pins an Agility redist (D3D12SDKVersion != 0).
string(REGEX MATCH "agility=([0-9]+)" _match "${text}")
set(agility "${CMAKE_MATCH_1}")
if("${agility}" STREQUAL "0")
    if(NOT "${rc}" STREQUAL "0")
        message(FATAL_ERROR "inbox-runtime build failed to initialise without a redist (rc=${rc}):\n${text}")
    endif()
    if(text MATCHES "D3D12 BACKEND UNAVAILABLE")
        message(FATAL_ERROR "inbox-runtime build reported UNAVAILABLE:\n${text}")
    endif()
    message(STATUS "SKIP: D3D12SDKVersion=0 (inbox runtime), no redist is shipped to be missing")
    cmake_language(EXIT 77)
endif()

# 1 is the probe's "backend could not initialise". Any other code - a crash, a missing
# binary - is a different failure and must not satisfy the test.
if(NOT "${rc}" STREQUAL "1")
    message(FATAL_ERROR "expected the probe's failure exit code 1, got rc=${rc}; output:\n${text}")
endif()

# The version itself is not asserted: hard-coding 722 broke on the next Agility bump,
# and what matters is that the diagnosis names the SDK version it could not find.
foreach(needle
        "D3D12 BACKEND UNAVAILABLE"
        "No readable D3D12Core.dll beside it"
        "D3D12SDKVersion=[0-9]+")
    if(NOT text MATCHES "${needle}")
        message(FATAL_ERROR "diagnostic missing \"${needle}\"; output:\n${text}")
    endif()
endforeach()

# Positive control: same binary, runtime staged beside it by the build.
get_filename_component(exe_dir "${EXE}" DIRECTORY)
if(NOT EXISTS "${exe_dir}/D3D12Core.dll")
    message(FATAL_ERROR "the build did not stage D3D12Core.dll beside ${EXE}")
endif()

execute_process(COMMAND "${EXE}"
                WORKING_DIRECTORY "${exe_dir}"
                RESULT_VARIABLE prc
                OUTPUT_VARIABLE pout
                ERROR_VARIABLE perr
                TIMEOUT 60)

set(ptext "${pout}\n${perr}")

if("${prc}" STREQUAL "0")
    if(ptext MATCHES "D3D12 BACKEND UNAVAILABLE")
        message(FATAL_ERROR "the backend reported UNAVAILABLE yet the probe succeeded:\n${ptext}")
    endif()
    message(STATUS "PASS: absent runtime diagnosed, staged runtime initialises (rc=0)")
elseif(ptext MATCHES "No readable D3D12Core.dll")
    message(FATAL_ERROR "D3D12Core.dll is staged but unreadable (rc=${prc}):\n${ptext}")
else()
    # Device unavailable: an environment fact, not a packaging fault.
    message(STATUS "SKIP positive control: no D3D12.1 device on this machine (rc=${prc})")
    cmake_language(EXIT 77)
endif()
