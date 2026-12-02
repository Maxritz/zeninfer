# Expert-cache parity: a MoE model must decode to the same token ids with the expert
# ring on as with it off, and the ring must actually have been used in the run that
# says it was on - otherwise the two runs agree because the cache never engaged.
#
# Three runs of one prompt:
#   off    - ZEN_EXPERT_CACHE empty; the decode path reads the mmap, this is the oracle
#   on     - SLOTS ring, stats on; ids must match `off` and hits must be non-zero
#   verify - same ring plus ZEN_EXPERT_CACHE_VERIFY, which re-checks every slot fill
#            against the mmap and against the backend's device upload table (a stale
#            upload aborts the process, so a non-zero rc fails here)
#   auto   - ZEN_EXPERT_CACHE=1 alone, so the runtime sizes (or declines) the ring
#            itself; ids must match `off` whether it engaged or not
#
# SLOTS is forced rather than defaulted because the runtime now declines the ring
# for a model whose experts already fit in memory (measured: Tiny-Moe at 35.1
# tok/s with a 24-slot ring against 38.0 off). An unforced run would therefore
# engage nothing on a small model and this check would pass vacuously.
#
# The model is a real GGUF, not a fixture, so the test skips (77) unless one is named.
# 3.29 is required for cmake_language(EXIT), the only way a script reports skip.
cmake_minimum_required(VERSION 3.29)

if(NOT DEFINED EXE)
    message(FATAL_ERROR "EXE must name the zen_generate_ids executable")
endif()
if(NOT DEFINED SLOTS OR SLOTS STREQUAL "")
    set(SLOTS 12)
endif()

set(model "${MODEL}")
if(model STREQUAL "" AND DEFINED ENV{ZEN_MOE_CACHE_MODEL})
    set(model "$ENV{ZEN_MOE_CACHE_MODEL}")
endif()
if(model STREQUAL "" OR NOT EXISTS "${model}")
    message(STATUS "SKIP: no MoE GGUF to check (set ZEN_MOE_CACHE_MODEL or -DZEN_MOE_CACHE_MODEL=<path>)")
    cmake_language(EXIT 77)
endif()

# Long enough to force slot refills on a ring that cannot hold the working set: with
# every expert resident no address is ever reused and the aliasing path is never run.
set(prompt "The quick brown fox jumps over the lazy dog")
set(max_new 32)
set(ids_regex "generated_ids=([0-9]+(,[0-9]+)*)")

function(run_generate label)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${ARGN}
                            "${EXE}" "${model}" --prompt-text "${prompt}" --max-new ${max_new}
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE out
                    ERROR_VARIABLE err
                    TIMEOUT 240)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "${label} run failed (rc=${rc}):\n${out}\n${err}")
    endif()
    if(NOT out MATCHES "${ids_regex}")
        message(FATAL_ERROR "${label} run printed no generated_ids:\n${out}\n${err}")
    endif()
    set("${label}_IDS" "${CMAKE_MATCH_1}" PARENT_SCOPE)
    set("${label}_LOG" "${out}\n${err}" PARENT_SCOPE)
endfunction()

run_generate(off ZEN_EXPERT_CACHE=)
run_generate(on ZEN_EXPERT_CACHE=1 ZEN_EXPERT_CACHE_STATS=1
                  ZEN_EXPERT_CACHE_SLOTS=${SLOTS})
run_generate(verify ZEN_EXPERT_CACHE=1 ZEN_EXPERT_CACHE_VERIFY=1
                    ZEN_EXPERT_CACHE_SLOTS=${SLOTS})
run_generate(auto ZEN_EXPERT_CACHE=1)

if(NOT "${on_IDS}" STREQUAL "${off_IDS}")
    message(FATAL_ERROR "cache-on ids differ from cache-off ids\n  off=${off_IDS}\n  on =${on_IDS}")
endif()
if(NOT "${verify_IDS}" STREQUAL "${off_IDS}")
    message(FATAL_ERROR "verify-byte ids differ from cache-off ids\n  off   =${off_IDS}\n  verify=${verify_IDS}")
endif()
if(NOT "${auto_IDS}" STREQUAL "${off_IDS}")
    message(FATAL_ERROR "auto-sized ring ids differ from cache-off ids\n  off =${off_IDS}\n  auto=${auto_IDS}")
endif()

# A cache that silently declined to configure would make the comparison above vacuous.
if(NOT on_LOG MATCHES "\\[expert-cache\\] expert-cache .*hits=([0-9]+)")
    message(FATAL_ERROR "the cache-on run printed no expert-cache stats, so it did not run:\n${on_LOG}")
endif()
if(NOT CMAKE_MATCH_1 GREATER 0)
    message(FATAL_ERROR "the cache-on run reported 0 hits, so the ring was never read:\n${on_LOG}")
endif()

message(STATUS "PASS: ${max_new} tokens identical with the expert cache off, on and verifying")
