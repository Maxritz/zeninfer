# An executable that exports D3D12SDKVersion has no inbox fallback: the D3D12 loader
# loads D3D12Core.dll from beside the exe and refuses to create a device when that file
# is absent. Shipping without the runtime therefore breaks the backend, and the only
# thing that makes it diagnosable is the backend saying so.
#
# This copies the probe into a directory that holds the executable and nothing else,
# runs it, and asserts that the backend's own explanation appears and the process fails.

if(NOT DEFINED EXE)
    message(FATAL_ERROR "EXE must name the probe executable")
endif()
if(NOT EXISTS "${EXE}")
    message(FATAL_ERROR "probe executable not found: ${EXE}")
endif()

set(dir "${CMAKE_CURRENT_BINARY_DIR}/agility_missing_runtime")
file(REMOVE_RECURSE "${dir}")
file(MAKE_DIRECTORY "${dir}")

get_filename_component(exe_name "${EXE}" NAME)
file(COPY "${EXE}" DESTINATION "${dir}")

# The whole point is the absence of the runtime: a leaked copy would test nothing.
if(EXISTS "${dir}/D3D12Core.dll")
    message(FATAL_ERROR "D3D12Core.dll reached the test directory: ${dir}")
endif()

execute_process(COMMAND "${dir}/${exe_name}"
                WORKING_DIRECTORY "${dir}"
                RESULT_VARIABLE rc
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
                TIMEOUT 120)

set(text "${out}\n${err}")

if("${rc}" STREQUAL "0")
    message(FATAL_ERROR "the probe reported success without D3D12Core.dll (rc=0)")
endif()

foreach(needle
        "D3D12 BACKEND UNAVAILABLE"
        "No readable D3D12Core.dll beside it"
        "D3D12SDKVersion=722")
    string(FIND "${text}" "${needle}" found)
    if(found EQUAL -1)
        message(FATAL_ERROR "diagnostic missing \"${needle}\" (rc=${rc}); output was:\n${text}")
    endif()
endforeach()

message(STATUS "PASS: missing Agility runtime reported clearly (rc=${rc})")
