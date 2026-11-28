// Query tokens per workgroup of the tiled prefill kernel, shared by
// shaders/flash_attention_tile.hlsl (FTOK) and the D3D12 host (dispatch grid divisor).
// They drifting apart fails nothing: the launch succeeds and covers the wrong number of
// tokens, which shows up as wrong ids or as timings over a different amount of work.
// CMakeLists.txt lists this in the shader rule's DEPENDS so a change rebuilds the CSO.
#define ZEN_FLASH_TOKENS_PER_WORKGROUP 8
