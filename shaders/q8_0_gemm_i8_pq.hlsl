// ZenInfer D3D12 backend: q8_0_gemm_i8 built with I8_PREQUANT=1.
//
// Same kernel, source and entry point as q8_0_gemm_i8.hlsl, but it consumes the int8
// activation blocks and per-(token, block) scales that q8_0_gemm_i8_prep.hlsl writes
// instead of re-deriving them from fp32 in every row block. Its own PSO keeps the
// default kernel's register/occupancy profile untouched.
#define I8_PREQUANT 1
#include "q8_0_gemm_i8.hlsl"
