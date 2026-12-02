# Quantised-KV parity: a run with ZEN_KV_QUANT=turbo3 must decode to the baseline's
# token ids, except at a step where the quantised run itself saw a near-tie.
#
# The contract is not id equality, and pretending it can be would make this test
# either dishonest or useless. A 3-bit key / 4-bit value codec reconstructs a key
# vector to ~18% of its L2 norm and a value vector to ~9.5%, so two candidates
# whose logits are within that noise are allowed to swap; a swap anywhere else
# means the codec is wired wrong, and that is what this test rejects.
#
# The rule:
#   * the first positional difference is the divergence; the quantised run's own
#     top1-top2 gap there must be <= EPS (0.05 logits), i.e. the run that made
#     the choice had almost nothing to choose between, and
#   * that difference must be a single inserted token (the tails realign after
#     it); anything more is a wiring bug.
# EPS is measured, not guessed: on the pinned prompt the four observed diffs had
# gaps 0.0203, 0.0571, 0.2212 and 0.2384, and only the first is below 0.05. The
# check is on the *quantised* run's gap because that is the distribution the
# differing decision was actually taken from.
#
# The prefill step must match exactly: it runs on the f32 KV neither path
# quantises, so a difference there is a wiring bug, not codec noise.
#
# Skips (77) unless ZEN_KV_QUANT_MODEL names a real GGUF: this needs a model.
cmake_minimum_required(VERSION 3.29)

if(NOT DEFINED EXE)
    message(FATAL_ERROR "EXE must name the zen_generate_ids executable")
endif()

set(model "${MODEL}")
if(model STREQUAL "" AND DEFINED ENV{ZEN_KV_QUANT_MODEL})
    set(model "$ENV{ZEN_KV_QUANT_MODEL}")
endif()
if(model STREQUAL "" OR NOT EXISTS "${model}")
    message(STATUS "SKIP: no GGUF to check (set ZEN_KV_QUANT_MODEL or -DZEN_KV_QUANT_MODEL=<path>)")
    cmake_language(EXIT 77)
endif()

set(EPS 0.05)
set(prompt_ids "5,6,25010,10")
set(max_new 16)

function(run_generate label)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${ARGN}
                            "${EXE}" "${model}" --prompt-ids "${prompt_ids}"
                            --max-new ${max_new} --dump-margins
                    RESULT_VARIABLE rc
                    OUTPUT_VARIABLE out
                    ERROR_VARIABLE err
                    TIMEOUT 600)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "${label} run failed (rc=${rc}):\n${out}\n${err}")
    endif()
    if(NOT out MATCHES "generated_ids=([0-9]+(,[0-9]+)*)")
        message(FATAL_ERROR "${label} run printed no generated_ids:\n${out}\n${err}")
    endif()
    set("${label}_IDS" "${CMAKE_MATCH_1}" PARENT_SCOPE)
    if(NOT out MATCHES "step_margins=([0-9eE.+-]+(,[0-9eE.+-]+)*)")
        message(FATAL_ERROR "${label} run printed no step_margins:\n${out}\n${err}")
    endif()
    set("${label}_MARGINS" "${CMAKE_MATCH_1}" PARENT_SCOPE)
    set("${label}_LOG" "${out}\n${err}" PARENT_SCOPE)
endfunction()

run_generate(base ZEN_KV_QUANT=)
run_generate(quant ZEN_KV_QUANT=turbo3)

# A codec that silently declined to configure would make the id comparison
# vacuous, so the run has to say it engaged.
if(NOT quant_LOG MATCHES "\\[kv-quant\\] turbo3 row_k=[0-9]+ B row_v=[0-9]+ B")
    message(FATAL_ERROR "the turbo3 run printed no [kv-quant] line, so the codec did not engage:\n${quant_LOG}")
endif()

string(REPLACE "," ";" base_ids "${base_IDS}")
string(REPLACE "," ";" quant_ids "${quant_IDS}")
string(REPLACE "," ";" margins "${quant_MARGINS}")
list(LENGTH base_ids n_base)
list(LENGTH quant_ids n_quant)
list(LENGTH margins n_marg)
if(NOT n_quant EQUAL n_base OR NOT n_marg EQUAL n_quant)
    message(FATAL_ERROR "token/margin counts disagree: base=${n_base} quant=${n_quant} margins=${n_marg}")
endif()

list(GET base_ids 0 base_first)
list(GET quant_ids 0 quant_first)
if(NOT base_first STREQUAL quant_first)
    message(FATAL_ERROR "the prefill token differs (${base_first} vs ${quant_first}); prefill is unquantised, so this is a wiring bug")
endif()

# Compare by first divergence, not position by position. A single near-tie swap
# inserts one token and shifts every later position, so a positional comparison
# would report the whole tail as differing. One inserted token is what the codec
# can do; more is a wiring bug.
list(LENGTH base_ids steps)
math(EXPR last "${steps} - 1")
set(p -1)
foreach(i RANGE 0 ${last})
    list(GET base_ids ${i} b)
    list(GET quant_ids ${i} q)
    if(NOT b STREQUAL q)
        set(p ${i})
        break()
    endif()
endforeach()

if(p EQUAL -1)
    message(STATUS "PASS: ${steps} tokens identical")
    return()
endif()

list(GET margins ${p} m)
if(m GREATER EPS)
    message(FATAL_ERROR "step ${p} differs (base=$(base_ids) vs quant) at a quantised top1-top2 gap of ${m}, above the ${EPS} near-tie bound\n  base =${base_IDS}\n  quant=${quant_IDS}\n  gaps =${quant_MARGINS}")
endif()

# From ${p} on, one sequence must be the other with a single token ignored
# there (a swap can insert and delete, so the tails realign with an offset of
# one in either or both). Anything less is a wiring bug.
list(LENGTH quant_ids n_quant)
list(LENGTH base_ids n_base)
set(shifted_ok FALSE)
foreach(case "1;0" "0;1" "1;1")
    list(GET case 0 ob)
    list(GET case 1 oq)
    math(EXPR n_base_end "${n_base} - 1 - ${ob}")
    math(EXPR n_quant_end "${n_quant} - 1 - ${oq}")
    if(n_base_end GREATER n_quant_end)
        set(match_end ${n_quant_end})
    else()
        set(match_end ${n_base_end})
    endif()
    if(match_end LESS ${p})
        continue()
    endif()
    set(ok TRUE)
    foreach(i RANGE ${p} ${match_end})
        math(EXPR jb "${i} + ${ob}")
        math(EXPR jq "${i} + ${oq}")
        list(GET base_ids ${jb} b)
        list(GET quant_ids ${jq} q)
        if(NOT b STREQUAL q)
            set(ok FALSE)
            break()
        endif()
    endforeach()
    if(ok)
        set(shifted_ok TRUE)
        break()
    endif()
endforeach()

if(NOT shifted_ok)
    message(FATAL_ERROR "the runs differ by more than one token at step ${p}\n  base =${base_IDS}\n  quant=${quant_IDS}\n  gaps =${quant_MARGINS}")
endif()

message(STATUS "PASS: ${steps} tokens, one near-tie token at step ${p} (quantised gap ${m} <= ${EPS}), tails realigned")
