// Split-K build of the int8-activation GEMM: four workgroups share each 128-row tile
// and each owns a quarter of the row's K blocks, halving nothing but the activation
// slab a single workgroup has to keep resident. The four partial tiles are summed by
// q8_0_gemm_i8_reduce. Included rather than compiled with an extra -D so the CMake
// shader spec list stays one entry per kernel.
#define I8_KSPLITS 4
#include "q8_0_gemm_i8.hlsl"
