#include "zen/quant.h"
#ifdef ZEN_HAS_D3D12
#include "zen/d3d12_backend.h"
#endif
#ifdef ZEN_HAS_HIP
#include "zen/hip_backend.h"
#endif
#include "zen/compute_pool.h"
#include "zen/diagnostics.h"
#include "zen/kernels.h"
#include "zen/resource_governor.h"
#include "iq_tables.h"
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <thread>
#include <atomic>
#include <cmath>
#include <array>
#include <cstring>
#include <limits>
#include <vector>
#ifdef ZEN_HAS_AVX2_KERNELS
#include <immintrin.h>
#endif

namespace zen::quant {
namespace {
// Route-share instrumentation (ZI-PERF): with ZEN_QGEMM_TRACE=1 the process
// prints, once at exit, how many gemv/gemm calls took each route (GPU / AVX2 /
// generic CPU). Counters also exist when the env is unset; the atomics are
// relaxed and the cost is negligible, while the print stays silent so perf
// measurements stay clean. This is the evidence for "is prefill actually
// taking the GPU gemm?" - the aggregated d3d12 stats line mixes every other
// op into the same dispatch count, so it cannot answer route questions.
#ifdef ZEN_HAS_D3D12
// Default on (opt out ZEN_D3D12_KQUANT=0): the D3D12 K-quant shaders are
// covered by the zen_d3d12_kquant_parity suite and token-identical
// on real models; without this, Q4_K/Q5_K (~most quantised models) silently
// run the host AVX2 fallback even when the GPU is enabled.
bool d3d12_kquant_enabled() noexcept {
    static const bool enabled=[](){const char* e=std::getenv("ZEN_D3D12_KQUANT");return !(e&&e[0]=='0');}();
    return enabled;
}
#endif
struct RouteCounters {
    std::atomic<unsigned long long> gpu_try{0};
    std::atomic<unsigned long long> gpu_ok{0};
    std::atomic<unsigned long long> cpu_avx2{0};
    std::atomic<unsigned long long> cpu_plain{0};
    // K-blocked Q8_0 GEMM dispatches (Priority 1). Split from cpu_avx2 so
    // ZEN_QGEMM_TRACE=1 can prove which AVX2 kernel a prefill took.
    std::atomic<unsigned long long> cpu_kblk{0};
};
RouteCounters g_gemv_routes;
RouteCounters g_gemm_routes;
void print_route_counters() {
    const char* want=std::getenv("ZEN_QGEMM_TRACE");
    if(!want||want[0]!='1')return;
    auto dump=[](const char* name,const RouteCounters& r){
        std::printf("[qgemm] %-4s gpu_try=%llu gpu_ok=%llu cpu_avx2=%llu cpu_plain=%llu cpu_kblk=%llu\n",name,
            static_cast<unsigned long long>(r.gpu_try.load()),
            static_cast<unsigned long long>(r.gpu_ok.load()),
            static_cast<unsigned long long>(r.cpu_avx2.load()),
            static_cast<unsigned long long>(r.cpu_plain.load()),
            static_cast<unsigned long long>(r.cpu_kblk.load()));
    };
    std::fflush(stdout);
    dump("gemv",g_gemv_routes);
    dump("gemm",g_gemm_routes);
    std::fflush(stdout);
}
const bool g_route_print_registered=[](){std::atexit(print_route_counters);return true;}();

std::uint16_t read16(const std::uint8_t* p) noexcept {
    return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8);
}
float half_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign=std::uint32_t(h&0x8000)<<16;
    std::uint32_t exp=(h>>10)&31, mant=h&1023, out{};
    if(exp==0){
        if(mant==0) out=sign;
        else { int e=-14; while((mant&1024)==0){mant<<=1;--e;} mant&=1023; out=sign|(std::uint32_t(e+127)<<23)|(mant<<13); }
    } else if(exp==31) out=sign|0x7f800000|(mant<<13);
    else out=sign|((exp+112)<<23)|(mant<<13);
    float f; std::memcpy(&f,&out,sizeof(f)); return f;
}
std::uint16_t float_to_half(float value) noexcept {
    std::uint32_t bits{}; std::memcpy(&bits,&value,sizeof(bits));
    const std::uint16_t sign=static_cast<std::uint16_t>((bits>>16)&0x8000u);
    const std::uint32_t exp=(bits>>23)&0xffu, mant=bits&0x7fffffu;
    if(exp==0xffu) {
        if(mant==0) return static_cast<std::uint16_t>(sign|0x7c00u);
        std::uint16_t payload=static_cast<std::uint16_t>(mant>>13);
        if(payload==0) payload=1;
        return static_cast<std::uint16_t>(sign|0x7c00u|payload);
    }
    if(exp==0) return sign; // Every binary32 subnormal is below the binary16 rounding range.
    const int e=static_cast<int>(exp)-127;
    if(e>15) return static_cast<std::uint16_t>(sign|0x7c00u);
    const std::uint32_t significand=0x800000u|mant;
    auto rounded_shift=[](std::uint32_t x,unsigned shift) noexcept -> std::uint32_t {
        if(shift==0) return x;
        if(shift>=32) return 0;
        const std::uint32_t q=x>>shift;
        const std::uint32_t mask=(std::uint32_t(1)<<shift)-1u;
        const std::uint32_t rem=x&mask, halfway=std::uint32_t(1)<<(shift-1);
        return q + (rem>halfway || (rem==halfway && (q&1u)) ? 1u : 0u);
    };
    if(e>=-14) {
        std::uint32_t hm=rounded_shift(mant,13);
        int he=e+15;
        if(hm==0x400u) { hm=0; ++he; }
        if(he>=31) return static_cast<std::uint16_t>(sign|0x7c00u);
        return static_cast<std::uint16_t>(sign|(std::uint16_t(he)<<10)|std::uint16_t(hm));
    }
    const unsigned shift=static_cast<unsigned>(-e-1); // 24 bits to 10-bit subnormal fraction.
    const std::uint32_t sub=rounded_shift(significand,shift);
    return static_cast<std::uint16_t>(sign|static_cast<std::uint16_t>(sub));
}
}

/**
 * Helper used by the K‑quant dequantizers.
 *
 * The 12‑byte packed scale array stores two 6‑bit values per scale index:
 *   - for j < 4: low nibble of q[j] (bits 0‑5) is the scale, high nibble of q[j+4] is the min.
 *   - for j >= 4: low nibble of q[j+4] (bits 0‑3) + high two bits of q[j-4] (bits 6‑7) form the scale;
 *     high nibble of q[j+4] (bits 4‑7) + low two bits of q[j] (bits 6‑7) form the min.
 */
void k_scale_min(unsigned j,const std::uint8_t* q,std::uint8_t& scale,std::uint8_t& min) noexcept {
    if(zen::cpu_has_bmi1()){
        if(j<4){
            scale=static_cast<std::uint8_t>(_bextr_u32(q[j],0,6));
            min=static_cast<std::uint8_t>(_bextr_u32(q[j+4],0,6));
        }else{
            scale=static_cast<std::uint8_t>(_bextr_u32(q[j+4],0,4)|(_bextr_u32(q[j-4],6,2)<<4));
            min=static_cast<std::uint8_t>(_bextr_u32(q[j+4],4,4)|(_bextr_u32(q[j],6,2)<<4));
        }
    }else{
        if(j<4){
            scale=std::uint8_t(q[j]&63u);
            min=std::uint8_t(q[j+4]&63u);
        }else{
            scale=std::uint8_t((q[j+4]&0x0fu)|((q[j-4]>>6)<<4));
            min=std::uint8_t((q[j+4]>>4)|((q[j]>>6)<<4));
        }
    }
}

// Helper: exact E8M0 to float semantics (same as GGML_E8M0_TO_FP32_HALF)
static inline float ggml_e8m0_to_fp32_half(uint8_t x) noexcept {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000 << x; // 2^(-128) * x
    } else {
        bits = (uint32_t)(x - 1) << 23; // 0.5 * 2^(x-127)
    }
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// Doubled E2M1 values for MXFP4, verbatim from ggml-common.h (kvalues_fp4).
// Code 0-7 = +0..+6 (doubled), code 8-15 = -0..-6 (doubled); -0 maps to 0.
static constexpr std::int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// ---------------------------------------------------------------------------
// ROCmFP4 (AMD Strix Halo / RDNA4 community format, ciru-ai/ROCmFPX fork).
//
// Two GGUF types share the Codebook10 value set:
//   type 100 q4_0_rocmfp4      { uint8_t qs[16]; uint8_t e[2]; } = 18 B
//   type 101 q4_0_rocmfp4_fast { uint8_t qs[16]; uint8_t e;   } = 17 B
// Codes map through kvalues_rocmfp4 (largest level retuned 12 -> 10 versus
// MXFP4). Scales are FINITE UNSIGNED E4M3 (UE4M3, bias 7) bytes: values 1..126
// decode to (8+M)*2^(E-10), byte 0 is subnormal M*2^-10, byte 0x7F is 0. The
// decoder consumes the "half" table because the codebook levels are the
// doubled E2M1 magnitudes.
// ---------------------------------------------------------------------------

// Codebook10, verbatim from rocmfp4.c (ciru-ai/ROCmFPX).
static constexpr std::int8_t kvalues_rocmfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 10, 0, -1, -2, -3, -4, -6, -8, -10
};

// UE4M3 (unsigned E4M3, bias 7) scale byte -> half-scale float.
// Bytes 0x00..0x7E are finite; 0x7F decodes to 0. Semantics mirror
// rocmfp4_scale_ue4m3_half from the fork: subnormal M*2^-10 for E==0,
// then (8+M)*2^(E-10) per exponent (i.e. (1+M/8) * 2^(E-7) in fp32 terms).
static inline float rocmfp4_ue4m3_to_fp32_half(std::uint8_t e) noexcept {
    if (e >= 0x7f) return 0.0f;
    const unsigned M = e & 7u;
    const unsigned E = e >> 3;
    if (E == 0) {
        // Subnormal in E4M3 terms: M * 2^-10. In fp32 this is a normal float:
        // 0 -> 0, M>0 -> exp field 127-10+floor(log2 M), mantissa fraction.
        // Cheapest exact route: ldexp on the integer.
        return std::ldexp(static_cast<float>(M), -10);
    }
    // (8 + M) * 2^(E-10) = (1 + M/8) * 2^(E-7).
    // fp32: exponent field 127+(E-7), mantissa M<<20.
    const std::uint32_t b = static_cast<std::uint32_t>(127 + E - 7) << 23
                          | static_cast<std::uint32_t>(M) << 20;
    float out;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

// GGML NVFP4's UE4M3 scale is half the nominal value, because the
// E2M1 lookup values are doubled. Upstream masks the exponent to four bits
// even for bytes with bit 7 set; 0x7f is the only NaN code mapped to zero.
static float nvfp4_scale(std::uint8_t x) noexcept {
    if(x==0 || x==0x7f)return 0.0f;
    const unsigned exp=(x>>3)&15u, mant=x&7u;
    const float raw=exp==0?std::ldexp(float(mant),-9):std::ldexp(1.0f+float(mant)/8.0f,int(exp)-7);
    return raw*0.5f;
}
static float f8_e4m3_to_float(std::uint8_t x) noexcept {
    const auto ax=std::uint8_t(x&0x7f);
    if(ax==0x7f)return std::numeric_limits<float>::quiet_NaN();
    const unsigned exp=(ax>>3)&15u, mant=ax&7u;
    const float value=exp==0?std::ldexp(float(mant),-9):std::ldexp(1.0f+float(mant)/8.0f,int(exp)-7);
    return (x&0x80u)?-value:value;
}
// Both encodings have only 256 byte values; compute them once rather than
// calling ldexp for every element/scale in every projection.
static const std::array<float,256>& f8_values() noexcept {
    static const auto values=[] {std::array<float,256> v{};for(unsigned i=0;i<256;++i)v[i]=f8_e4m3_to_float(std::uint8_t(i));return v;}();
    return values;
}
static const std::array<float,256>& nvfp4_scales() noexcept {
    static const auto values=[] {std::array<float,256> v{};for(unsigned i=0;i<256;++i)v[i]=nvfp4_scale(std::uint8_t(i));return v;}();
    return values;
}
static std::uint64_t read64_le(const std::uint8_t* p) noexcept {
    std::uint64_t value=0;for(unsigned i=0;i<8;++i)value|=std::uint64_t(p[i])<<(8*i);return value;
}
static std::uint32_t read32_le(const std::uint8_t* p) noexcept {
    return std::uint32_t(p[0])|(std::uint32_t(p[1])<<8)|(std::uint32_t(p[2])<<16)|(std::uint32_t(p[3])<<24);
}

const std::vector<Format>& registry() {
    static const std::vector<Format> f=[] {
        std::vector<Format> v{
            {"F32",Encoding::fp32,32,1,4,true,"IEEE-754 binary32"},
            {"F16",Encoding::fp16,16,1,2,true,"IEEE-754 binary16"},
            {"BF16",Encoding::bf16,16,1,2,true,"IEEE-754 bfloat16"},
            {"F64",Encoding::fp64,64,1,8,true,"IEEE-754 binary64, converted to FP32"},
            {"F8_E4M3",Encoding::fp8_e4m3,8,1,1,true,"OCP FP8 E4M3 finite-numbers encoding"},
            {"I8",Encoding::i8,8,1,1,true,"Signed 8-bit integer, converted to FP32"},
            {"I16",Encoding::i16,16,1,2,true,"Signed 16-bit integer, converted to FP32"},
            {"I32",Encoding::i32,32,1,4,true,"Signed 32-bit integer, converted to FP32"},
            {"I64",Encoding::i64,64,1,8,true,"Signed 64-bit integer, converted to FP32"},
            {"Q1_0",Encoding::q1_0,1,128,18,true,"GGML Q1_0: fp16 scale plus 128 packed signs"},
            {"Q2_0",Encoding::q2_0,2,64,18,true,"GGML Q2_0: fp16 scale plus 64 packed 2-bit codes"},
            {"Q8_1",Encoding::q8_1,8,32,36,true,"Current GGML Q8_1: fp16 scale and sum plus 32 signed quants"},
            {"Q8_1_F32",Encoding::q8_1_f32,8,32,40,true,"Legacy GGML Q8_1: fp32 scale and sum plus 32 signed quants"},
            {"NVFP4",Encoding::nvfp4,4,64,36,true,"GGML NVFP4: four UE4M3 scales and E2M1 nibbles"},
            {"Q4_0",Encoding::q4_0,4,32,18,true,"GGML Q4_0 block: fp16 scale plus 16 packed bytes"},
            {"Q4_1",Encoding::q4_1,4,32,20,true,"GGML Q4_1 block: fp16 scale, fp16 minimum and 16 packed bytes"},
            {"Q5_0",Encoding::q5_0,5,32,22,true,"GGML Q5_0 block"},
            {"Q5_1",Encoding::q5_1,5,32,24,true,"GGML Q5_1 block: fp16 scale, fp16 minimum, 32 high bits and 16 packed bytes"},
            {"Q8_0",Encoding::q8_0,8,32,34,true,"GGML Q8_0 block: fp16 scale plus 32 signed bytes"},
            {"Q3_K",Encoding::q3_k,3,256,110,true,"GGML Q3_K super-block"},
            {"Q6_K",Encoding::q6_k,6,256,210,true,"GGML Q6_K super-block"},
            {"IQ4_NL",Encoding::iq4_nl,4,32,18,true,"GGML non-linear 4-bit lookup quantisation"},
            {"TERNARY2",Encoding::ternary,2,4,1,true,"Generic 2-bit codes: 00=-1, 01=0, 10=+1, 11=reserved"},
            {"TQ1_0",Encoding::tq1_0,2,256,54,true,"GGML ternary base-3 packing: 256 values per block"},
            {"TQ2_0",Encoding::tq2_0,2,256,66,true,"GGML ternary 2-bit packing: 256 values per block"}
        };
        for(unsigned b=1;b<=18;++b) {
            const unsigned bytes=(32*b+7)/8;
            std::string name="Q";name+=std::to_string(b);name+="_SIGNED";
            v.push_back({std::move(name),Encoding::signed_uniform,
                         static_cast<std::uint8_t>(b),32,static_cast<std::uint16_t>(bytes),true,
                         "Generic signed bit-packed block; one caller-supplied scale"});
        }
        v.push_back({"Q2_K",Encoding::q2_k,2,256,84,true,"GGML Q2_K super-block: 16 packed scales/mins, 2-bit quants"});
        v.push_back({"Q4_K",Encoding::q4_k,4,256,144,true,"GGML Q4_K super-block: fp16 d/dmin, 12-byte 6-bit scales/mins, 4-bit quants"});
        v.push_back({"Q5_K",Encoding::q5_k,5,256,176,true,"GGML Q5_K super-block: Q4_K plus a 32-byte high-bit plane"});
        v.push_back({"Q8_K",Encoding::q8_k,8,256,292,true,"GGML Q8_K super-block: f32 delta plus 256 signed quants"});
        v.push_back({"IQ1_S",Encoding::iq1_s,1,256,50,true,"GGML IQ1_S: 1.5625 bpw grid super-block"});
        v.push_back({"IQ1_M",Encoding::iq1_m,1,256,56,true,"GGML IQ1_M: 1.75 bpw grid super-block"});
        v.push_back({"IQ2_XXS",Encoding::iq2_xxs,2,256,66,true,"GGML IQ2_XXS: 2.0625 bpw grid super-block"});
        v.push_back({"IQ2_XS",Encoding::iq2_xs,2,256,74,true,"GGML IQ2_XS: 2.3125 bpw grid super-block"});
        v.push_back({"IQ2_S",Encoding::iq2_s,2,256,82,true,"GGML IQ2_S: 2.5625 bpw grid super-block"});
        v.push_back({"IQ3_XXS",Encoding::iq3_xxs,3,256,98,true,"GGML IQ3_XXS: 3.0625 bpw grid super-block"});
        v.push_back({"IQ3_S",Encoding::iq3_s,3,256,110,true,"GGML IQ3_S: 3.3125 bpw grid super-block"});
        v.push_back({"IQ4_XS",Encoding::iq4_xs,4,256,136,true,"GGML IQ4_XS: non-linear 4-bit with per-32 scales"});
        v.push_back({"MXFP4",Encoding::mxfp4,4,32,17,true,"GGML MXFP4: E8M0 scale plus 16 packed 4-bit e2m1-doubled nibbles"});
        v.push_back({"Q4_0_ROCMFP4",Encoding::rocmfp4,4,32,18,true,"ROCmFP4 dual-scale: two UE4M3 half-block scales plus 16 packed Codebook10 nibbles (ciru-ai/ROCmFPX)"});
        v.push_back({"Q4_0_ROCMFP4_FAST",Encoding::rocmfp4_fast,4,32,17,true,"ROCmFP4 fast: one UE4M3 scale plus 16 packed Codebook10 nibbles (ciru-ai/ROCmFPX)"});
        v.push_back({"PTQ1_0",Encoding::ptq1_0,2,128,28,true,"Prism PTQ1_0: TQ1_0 base-3 trit packing at group size 128, one f16 scale per 128 weights (PrismML fork)"});
        v.push_back({"PQ2_0",Encoding::pq2_0,2,128,34,true,"Prism PQ2_0 (GGUF type 142): 2-bit slots per weight at group size 128, one f16 scale per 128 weights; slots carry {-d,0,+d,+2d} (TQ2_0 plane layout at half width)"});
        return v;
    }();
    return f;
}
const Format* find(std::string_view n) noexcept {
    for(const auto& f:registry()) if(f.name==n) return &f;
    return nullptr;
}
bool decode_fp16(const std::uint16_t* src,float* dst,std::size_t n) noexcept {
    if(!src||!dst)return false;
    for(std::size_t i=0;i<n;++i)dst[i]=half_to_float(src[i]);
    return true;
}
bool encode_fp16(const float* src,std::uint16_t* dst,std::size_t n) noexcept {
    if(!src||!dst)return false;
    for(std::size_t i=0;i<n;++i)dst[i]=float_to_half(src[i]);
    return true;
}
bool dequantize(const Format& f,const std::uint8_t* src,std::size_t n,float* dst,float scale) noexcept {
    if(!src||!dst||!std::isfinite(scale))return false;
    switch(f.encoding) {
    case Encoding::fp32:
        if(f.bits!=32)return false;
        for(std::size_t i=0;i<n;++i)std::memcpy(dst+i,src+i*4,4);
        return true;
    case Encoding::fp16:
        for(std::size_t i=0;i<n;++i)dst[i]=half_to_float(read16(src+i*2));
        return true;
    case Encoding::bf16:
        // bfloat16 is the high half of a binary32: widen the 16 bits and
        // reinterpret, so no rounding step is needed.
        for(std::size_t i=0;i<n;++i){
            const std::uint32_t bits=std::uint32_t(read16(src+i*2))<<16;
            float v;std::memcpy(&v,&bits,sizeof(v));dst[i]=v;
        }
        return true;
    case Encoding::fp64:
        for(std::size_t i=0;i<n;++i){const auto bits=read64_le(src+8*i);double v;std::memcpy(&v,&bits,8);dst[i]=static_cast<float>(v);}return true;
    case Encoding::fp8_e4m3: {
        const auto& table=f8_values();
        for(std::size_t i=0;i<n;++i)dst[i]=table[src[i]];
        return true;
    }
    case Encoding::i8:
        for(std::size_t i=0;i<n;++i)dst[i]=float(src[i]<128?int(src[i]):int(src[i])-256);
        return true;
    case Encoding::i16:
        for(std::size_t i=0;i<n;++i){const auto v=read16(src+2*i);dst[i]=float(v<32768?int(v):int(v)-65536);}return true;
    case Encoding::i32:
        for(std::size_t i=0;i<n;++i){const auto u=read32_le(src+4*i);std::int32_t v;std::memcpy(&v,&u,4);dst[i]=float(v);}return true;
    case Encoding::i64:
        for(std::size_t i=0;i<n;++i){const auto u=read64_le(src+8*i);std::int64_t v;std::memcpy(&v,&u,8);dst[i]=float(v);}return true;
    case Encoding::q1_0:
        if(n%128)return false;
        for(std::size_t b=0;b<n/128;++b){const auto* p=src+b*18;const float d=half_to_float(read16(p));
            for(unsigned j=0;j<128;++j)dst[b*128+j]=(p[2+j/8]&(1u<<(j%8)))?d:-d;}
        return true;
    case Encoding::q2_0:
        if(n%64)return false;
        for(std::size_t b=0;b<n/64;++b){const auto* p=src+b*18;const float d=half_to_float(read16(p));
            for(unsigned j=0;j<64;++j)dst[b*64+j]=float(int((p[2+j/4]>>((j%4)*2))&3u)-1)*d;}
        return true;
    case Encoding::q8_1:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){const auto* p=src+b*36;const float d=half_to_float(read16(p));
            for(unsigned j=0;j<32;++j){const auto v=p[4+j];dst[b*32+j]=float(v<128?int(v):int(v)-256)*d;}}
        return true;
    case Encoding::q8_1_f32:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){const auto* p=src+b*40;const auto bits=read32_le(p);float d;std::memcpy(&d,&bits,4);
            for(unsigned j=0;j<32;++j){const auto v=p[8+j];dst[b*32+j]=float(v<128?int(v):int(v)-256)*d;}}
        return true;
    case Encoding::nvfp4: {
        if(n%64)return false;
        const auto& table=nvfp4_scales();
        for(std::size_t b=0;b<n/64;++b){const auto* p=src+b*36;
            for(unsigned group=0;group<4;++group){const float d=table[p[group]];
                for(unsigned j=0;j<8;++j){const auto q=p[4+group*8+j];
                    dst[b*64+group*16+j]=float(kvalues_mxfp4[q&15u])*d;
                    dst[b*64+group*16+j+8]=float(kvalues_mxfp4[q>>4])*d;}}}
        return true;
    }
    case Encoding::q4_1:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*20; const float d=half_to_float(read16(p)),m=half_to_float(read16(p+2));
            for(unsigned j=0;j<16;++j){const auto q=p[4+j];
                dst[b*32+j]=(int(q&15u))*d+m;dst[b*32+j+16]=(int(q>>4))*d+m;}
        }
        return true;
    case Encoding::q5_1:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*24; const float d=half_to_float(read16(p)),m=half_to_float(read16(p+2));
            const std::uint32_t qh=std::uint32_t(p[4])|(std::uint32_t(p[5])<<8)|(std::uint32_t(p[6])<<16)|(std::uint32_t(p[7])<<24);
            for(unsigned j=0;j<16;++j){const auto lo=p[8+j];
                const int hi0=int((qh>>j)&1u)<<4, hi1=int((qh>>(j+16))&1u)<<4;
                dst[b*32+j]=(int(lo&15u)+hi0)*d+m;
                dst[b*32+j+16]=(int(lo>>4)+hi1)*d+m;
            }
        }
        return true;
    case Encoding::q4_0:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*18; const float d=half_to_float(read16(p));
            for(unsigned j=0;j<16;++j){const auto q=p[2+j];dst[b*32+j]=(int(q&15)-8)*d;dst[b*32+j+16]=(int(q>>4)-8)*d;}
        }
        return true;
    case Encoding::q5_0:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*22; const float d=half_to_float(read16(p));
            const std::uint32_t qh=std::uint32_t(p[2])|(std::uint32_t(p[3])<<8)|(std::uint32_t(p[4])<<16)|(std::uint32_t(p[5])<<24);
            for(unsigned j=0;j<16;++j){const auto lo=p[6+j];
                const int hi0=int((qh>>j)&1u)<<4, hi1=int((qh>>(j+16))&1u)<<4;
                dst[b*32+j]=(int(lo&15u)+hi0-16)*d;
                dst[b*32+j+16]=(int(lo>>4)+hi1-16)*d;
            }
        }
        return true;
    case Encoding::q8_0:
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto*p=src+b*34;const float d=half_to_float(read16(p));
            for(unsigned j=0;j<32;++j)dst[b*32+j]=static_cast<std::int8_t>(p[2+j])*d;
        }
        return true;
    case Encoding::q2_k:
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*84;
            const float d=half_to_float(read16(p+80)), dmin=half_to_float(read16(p+82));
            const std::uint8_t* scales=p; const std::uint8_t* q=p+16;
            unsigned is=0, out=b*256;
            for(unsigned j=0;j<256;j+=128){
                unsigned shift=0;
                for(std::size_t l=0;l<4;++l){
                    std::uint8_t sc=scales[is++];
                    const float dl=d*float(sc&15u), ml=dmin*float(sc>>4);
                    for(unsigned k=0;k<16;++k)dst[out++]=dl*float((q[k]>>shift)&3u)-ml;
                    sc=scales[is++];
                    const float dh=d*float(sc&15u), mh=dmin*float(sc>>4);
                    for(unsigned k=0;k<16;++k)dst[out++]=dh*float((q[16+k]>>shift)&3u)-mh;
                    shift+=2;
                }
                q+=32;
            }
        }
        return true;
    case Encoding::q4_k:
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*144;
            const float d=half_to_float(read16(p)), dmin=half_to_float(read16(p+2));
            const std::uint8_t* scales=p+4; const std::uint8_t* q=p+16;
            unsigned is=0, out=b*256;
            for(unsigned j=0;j<256;j+=64){
                std::uint8_t sc{}, m{};
                k_scale_min(is+0,scales,sc,m);
                const float d1=d*float(sc), m1=dmin*float(m);
                k_scale_min(is+1,scales,sc,m);
                const float d2=d*float(sc), m2=dmin*float(m);
                for(unsigned l=0;l<32;++l)dst[out++]=d1*float(q[l]&15u)-m1;
                for(unsigned l=0;l<32;++l)dst[out++]=d2*float(q[l]>>4)-m2;
                q+=32; is+=2;
            }
        }
        return true;
    case Encoding::q5_k:
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*176;
            const float d=half_to_float(read16(p)), dmin=half_to_float(read16(p+2));
            const std::uint8_t* scales=p+4; const std::uint8_t* qh=p+16; const std::uint8_t* ql=p+48;
            unsigned is=0, out=b*256; std::uint8_t u1=1, u2=2;
            for(unsigned j=0;j<256;j+=64){
                std::uint8_t sc{}, m{};
                k_scale_min(is+0,scales,sc,m);
                const float d1=d*float(sc), m1=dmin*float(m);
                k_scale_min(is+1,scales,sc,m);
                const float d2=d*float(sc), m2=dmin*float(m);
                for(unsigned l=0;l<32;++l)dst[out++]=d1*float((ql[l]&15u)+((qh[l]&u1)?16u:0u))-m1;
                for(unsigned l=0;l<32;++l)dst[out++]=d2*float((ql[l]>>4)+((qh[l]&u2)?16u:0u))-m2;
                ql+=32; is+=2; u1=static_cast<std::uint8_t>(u1<<2); u2=static_cast<std::uint8_t>(u2<<2);
            }
        }
        return true;
    case Encoding::q3_k:
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*110; const auto* hm=p; const auto* q=p+32;
            const float dall=half_to_float(read16(p+108));
            std::uint32_t aux[4]{}; std::memcpy(aux,p+96,12); const std::uint32_t tmp=aux[2];
            aux[2]=((aux[0]>>4)&0x0f0f0f0fu)|(((tmp>>4)&0x03030303u)<<4);
            aux[3]=((aux[1]>>4)&0x0f0f0f0fu)|(((tmp>>6)&0x03030303u)<<4);
            aux[0]=(aux[0]&0x0f0f0f0fu)|(((tmp>>0)&0x03030303u)<<4);
            aux[1]=(aux[1]&0x0f0f0f0fu)|(((tmp>>2)&0x03030303u)<<4);
            const auto* scales=reinterpret_cast<const std::int8_t*>(aux);
            unsigned is=0, mask=1, out=0;
            for(unsigned n128=0;n128<256;n128+=128){ unsigned shift=0;
                for(unsigned j=0;j<4;++j){
                    float dl=dall*float(scales[is++]-32);
                    for(unsigned l=0;l<16;++l)dst[b*256+out++]=dl*(int((q[l]>>shift)&3u)-((hm[l]&mask)?0:4));
                    dl=dall*float(scales[is++]-32);
                    for(unsigned l=0;l<16;++l)dst[b*256+out++]=dl*(int((q[l+16]>>shift)&3u)-((hm[l+16]&mask)?0:4));
                    shift+=2; mask<<=1;
                } q+=32;
            }
        }
        return true;
    case Encoding::q6_k:
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*210; const auto* ql=p; const auto* qh=p+128;
            const auto* sc=reinterpret_cast<const std::int8_t*>(p+192); const float d=half_to_float(read16(p+208));
            for(unsigned n128=0;n128<256;n128+=128){
                for(unsigned l=0;l<32;++l){ const unsigned is=l/16;
                    const int q1=int((ql[l]&15u)|(((qh[l]>>0)&3u)<<4))-32;
                    const int q2=int((ql[l+32]&15u)|(((qh[l]>>2)&3u)<<4))-32;
                    const int q3=int((ql[l]>>4)|(((qh[l]>>4)&3u)<<4))-32;
                    const int q4=int((ql[l+32]>>4)|(((qh[l]>>6)&3u)<<4))-32;
                    const std::size_t base=b*256+(n128)+l;
                    dst[base+0]=d*sc[is+0]*q1; dst[base+32]=d*sc[is+2]*q2;
                    dst[base+64]=d*sc[is+4]*q3; dst[base+96]=d*sc[is+6]*q4;
                } ql+=64; qh+=32; sc+=8;
            }
        }
        return true;
    case Encoding::iq4_nl: {
        static constexpr std::int8_t lut[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){ const auto* p=src+b*18; const float d=half_to_float(read16(p));
            for(unsigned j=0;j<16;++j){dst[b*32+j]=d*lut[p[2+j]&15u];dst[b*32+j+16]=d*lut[p[2+j]>>4];}
        } return true;
    }
    case Encoding::q8_k:
        // GGML Q8_K: f32 delta, 256 signed quants, 16 per-16 sums (the sums are
        // a dot-product acceleration hint and are not needed to decode). 292 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*292; float d;std::memcpy(&d,p,4);
            for(unsigned j=0;j<256;++j)dst[b*256+j]=d*float(static_cast<std::int8_t>(p[4+j]));
        }
        return true;
    case Encoding::tq2_0:
        // GGML TQ2_0: 64 bytes of 2-bit ternary codes, code c maps to (c-1)*d
        // with c in {0,1,2,3} -> {-d,0,+d,+2d}; f16 delta at offset 64. 66 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*66; const float d=half_to_float(read16(p+64)); const auto* qs=p;
            unsigned out=0;
            for(unsigned j=0;j<64;j+=32)for(std::size_t l=0;l<4;++l)for(unsigned m=0;m<32;++m)
                dst[b*256+out++]=float(int((qs[j+m]>>(2*l))&3u)-1)*d;
        }
        return true;
    case Encoding::tq1_0: {
        // GGML TQ1_0: 48 bytes of base-3 packed quants (5 digits per byte,
        // least-significant digit first) plus 4 bytes holding the last 16
        // values at 4 digits per byte; digit d maps to (d-1)*d_scale. 54 B.
        if(n%256)return false;
        static constexpr unsigned pow3[6]={1,3,9,27,81,243};
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*54; const float d=half_to_float(read16(p+52));
            const auto* qs=p; const auto* qh=p+48;
            auto digit=[&](std::uint8_t byte,unsigned k){
                // The upstream digit extraction truncates byte*3^k to 8 bits
                // before scaling; the truncation is part of the format.
                const std::uint8_t q=static_cast<std::uint8_t>(byte*pow3[k]);
                return float(int(static_cast<unsigned>(q)*3u>>8)-1)*d;
            };
            unsigned out=0;
            for(unsigned nn=0;nn<5;++nn)for(unsigned m=0;m<32;++m)dst[b*256+out++]=digit(qs[m],nn);
            for(unsigned nn=0;nn<5;++nn)for(unsigned m=32;m<48;++m)dst[b*256+out++]=digit(qs[m],nn);
            for(unsigned nn=0;nn<4;++nn)for(unsigned j=0;j<4;++j)dst[b*256+out++]=digit(qh[j],nn);
        }
        return true;
    }
    case Encoding::iq4_xs: {
        // GGML IQ4_XS: 128 bytes of non-linear 4-bit codes (same 16-entry LUT
        // as IQ4_NL) with an 8-level scale per 32 values. Scale packing: low
        // 4 bits from scales_l (two per byte), high 2 bits from scales_h,
        // stored biased by 32. 136 B.
        if(n%256)return false;
        static constexpr std::int8_t lut[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*136; const float d=half_to_float(read16(p));
            const std::uint16_t scales_h=read16(p+2); const auto* scales_l=p+4; const auto* qs=p+8;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                const unsigned ls=((scales_l[ib/2]>>(4*(ib%2)))&0xfu)|(((scales_h>>(2*ib))&3u)<<4);
                const float dl=d*(float(ls)-32.0f);
                for(unsigned j=0;j<16;++j){dst[b*256+out+j]=dl*float(lut[qs[j]&15u]);dst[b*256+out+16+j]=dl*float(lut[qs[j]>>4]);}
                out+=32; qs+=16;
            }
        }
        return true;
    }
    case Encoding::iq2_xxs: {
        // GGML IQ2_XXS: 32 u16 words per super-block. Each 8-byte group holds
        // four grid indices (bytes 0-3) and a 28-bit sign field plus a 4-bit
        // scale (bytes 4-7); grid values are 8 bytes of a u64 codebook entry.
        // 66 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*66; const float d=half_to_float(read16(p)); const auto* qs=p+2;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                std::uint32_t aux[2];std::memcpy(aux,qs+8*ib,8);
                const auto* aux8=reinterpret_cast<const std::uint8_t*>(aux);
                const float db=d*(0.5f+float(aux[1]>>28))*0.25f;
                for(std::size_t l=0;l<4;++l){
                    const auto* grid=reinterpret_cast<const std::uint8_t*>(&detail::iq2xxs_grid[aux8[l]]);
                    const std::uint8_t signs=detail::ksigns_iq2xs[zen::cpu_has_bmi2()?static_cast<std::uint8_t>(_pext_u32(aux[1],0x7Fu<<(7*l))):static_cast<std::uint8_t>((aux[1]>>(7*l))&127u)];
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=db*float(grid[j])*((signs&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                    out+=8;
                }
            }
        }
        return true;
    }
    case Encoding::iq2_xs: {
        // GGML IQ2_XS: 32 u16 words, each split into a 9-bit grid index and a
        // 7-bit sign field; one 8-bit scale per 32 values (two 4-bit halves).
        // 74 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*74; const float d=half_to_float(read16(p));
            const auto* qs=p+2; const auto* scales=p+66;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                const float db[2]={d*(0.5f+float(scales[ib]&0xf))*0.25f,d*(0.5f+float(scales[ib]>>4))*0.25f};
                for(std::size_t l=0;l<4;++l){
                    const std::uint16_t idx=read16(qs+2*(4*ib+l));
                    const auto* grid=reinterpret_cast<const std::uint8_t*>(&detail::iq2xs_grid[idx&511u]);
                    const std::uint8_t signs=detail::ksigns_iq2xs[idx>>9];
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=db[l/2]*float(grid[j])*((signs&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                    out+=8;
                }
            }
        }
        return true;
    }
    case Encoding::iq2_s: {
        // GGML IQ2_S: 64 bytes of low grid bits, 8 bytes of high bits (two per
        // 32 values, combined with (8-2l) shifts into a 10-bit index), 32 sign
        // bytes and 8 scale bytes. 82 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*82; const float d=half_to_float(read16(p));
            const auto* qs=p+2; const auto* qh=qs+64; const auto* scales=qh+8; const auto* signs=qs+32;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                const float db[2]={d*(0.5f+float(scales[ib]&0xf))*0.25f,d*(0.5f+float(scales[ib]>>4))*0.25f};
                for(std::size_t l=0;l<4;++l){
                    const auto* grid=reinterpret_cast<const std::uint8_t*>(&detail::iq2s_grid[qs[l]|((qh[ib]<<(8-2*l))&0x300u)]);
                    const std::uint8_t sg=signs[4*ib+l];
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=db[l/2]*float(grid[j])*((sg&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                    out+=8;
                }
                qs+=4;
            }
        }
        return true;
    }
    case Encoding::iq3_xxs: {
        // GGML IQ3_XXS: 64 bytes of 8-bit grid indices (two 4-value u32 grid
        // entries per 8 outputs) followed by 32 bytes holding a 4-bit scale
        // and four 7-bit sign fields per 32 values. 98 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*98; const float d=half_to_float(read16(p));
            const auto* qs=p+2; const auto* ssh=qs+64;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                std::uint32_t aux;std::memcpy(&aux,ssh+4*ib,4);
                const float db=d*(0.5f+float(aux>>28))*0.5f;
                for(std::size_t l=0;l<4;++l){
                    const std::uint8_t signs=detail::ksigns_iq2xs[(aux>>(7*l))&127u];
                    const auto* g1=reinterpret_cast<const std::uint8_t*>(&detail::iq3xxs_grid[qs[2*l]]);
                    const auto* g2=reinterpret_cast<const std::uint8_t*>(&detail::iq3xxs_grid[qs[2*l+1]]);
                    for(unsigned j=0;j<4;++j){
                        dst[b*256+out+j]=db*float(g1[j])*((signs&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                        dst[b*256+out+4+j]=db*float(g2[j])*((signs&detail::kmask_iq2xs[j+4])?-1.0f:1.0f);
                    }
                    out+=8;
                }
                qs+=8;
            }
        }
        return true;
    }
    case Encoding::iq3_s: {
        // GGML IQ3_S: 64 bytes of 8-bit grid indices with a 9th bit interleaved
        // from qh, 32 sign bytes and 4 scale bytes (one 4-bit scale per 64
        // values, scaled by (1+2*s)). 110 B.
        if(n%256)return false;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*110; const float d=half_to_float(read16(p));
            const auto* qs=p+2; const auto* qh=qs+64; const auto* signs=qh+8; const auto* scales=signs+32;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;ib+=2){
                const float db1=d*(1.0f+2.0f*float(scales[ib/2]&0xf));
                const float db2=d*(1.0f+2.0f*float(scales[ib/2]>>4));
                for(std::size_t l=0;l<4;++l){
                    const auto* g1=reinterpret_cast<const std::uint8_t*>(&detail::iq3s_grid[qs[2*l]|((qh[0]<<(8-2*l))&0x100u)]);
                    const auto* g2=reinterpret_cast<const std::uint8_t*>(&detail::iq3s_grid[qs[2*l+1]|((qh[0]<<(7-2*l))&0x100u)]);
                    const std::uint8_t sg=signs[l];
                    for(unsigned j=0;j<4;++j){
                        dst[b*256+out+j]=db1*float(g1[j])*((sg&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                        dst[b*256+out+4+j]=db1*float(g2[j])*((sg&detail::kmask_iq2xs[j+4])?-1.0f:1.0f);
                    }
                    out+=8;
                }
                qs+=8;signs+=4;
                for(std::size_t l=0;l<4;++l){
                    const auto* g1=reinterpret_cast<const std::uint8_t*>(&detail::iq3s_grid[qs[2*l]|((qh[1]<<(8-2*l))&0x100u)]);
                    const auto* g2=reinterpret_cast<const std::uint8_t*>(&detail::iq3s_grid[qs[2*l+1]|((qh[1]<<(7-2*l))&0x100u)]);
                    const std::uint8_t sg=signs[l];
                    for(unsigned j=0;j<4;++j){
                        dst[b*256+out+j]=db2*float(g1[j])*((sg&detail::kmask_iq2xs[j])?-1.0f:1.0f);
                        dst[b*256+out+4+j]=db2*float(g2[j])*((sg&detail::kmask_iq2xs[j+4])?-1.0f:1.0f);
                    }
                    out+=8;
                }
                qh+=2;qs+=8;signs+=4;
            }
        }
        return true;
    }
    case Encoding::iq1_s: {
        // GGML IQ1_S: 32 bytes of low grid bits plus 16 bytes of u16 words
        // (3 high index bits, 3 scale bits, 1 sign bit per 32 values). Grid
        // values are signed bytes offset by +-1/8. 50 B.
        if(n%256)return false;
        constexpr float delta=0.125f;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*50; const float d=half_to_float(read16(p)); const auto* qs=p+2;
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                const std::uint16_t h=read16(p+34+2*ib);
                const float dl=d*(2.0f*float((h>>12)&7u)+1.0f);
                const float dd=(h&0x8000u)?-delta:delta;
                for(std::size_t l=0;l<4;++l){
                    const auto* grid=reinterpret_cast<const std::int8_t*>(&detail::iq1s_grid[qs[l]|(((h>>(3*l))&7u)<<8)]);
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=dl*(float(grid[j])+dd);
                    out+=8;
                }
                qs+=4;
            }
        }
        return true;
    }
    case Encoding::iq1_m: {
        // GGML IQ1_M: 32 bytes of low grid bits, 16 bytes of high bits and 8
        // bytes of packed scales: a f16 super-scale assembled from four nibbles
        // plus two 3-bit sub-scales and two sign bits per 32 values. 56 B.
        if(n%256)return false;
        constexpr float delta=0.125f;
        for(std::size_t b=0;b<n/256;++b){
            const auto* p=src+b*56; const auto* qs=p; const auto* qh=p+32; const auto* sc=p+48;
            const std::uint16_t scale=static_cast<std::uint16_t>((read16(sc)>>12)|((read16(sc+2)>>8)&0xf0u)
                                            |((read16(sc+4)>>4)&0xf00u)|(read16(sc+6)&0xf000u));
            const float d=half_to_float(scale);
            unsigned out=0;
            for(std::size_t ib=0;ib<8;++ib){
                const std::uint16_t s16=read16(sc+2*(ib/2));
                const float dl1=d*(2.0f*float((s16>>(6*(ib%2)))&7u)+1.0f);
                const float dl2=d*(2.0f*float((s16>>(6*(ib%2)+3))&7u)+1.0f);
                const std::uint16_t h0=read16(qh+2*ib);
                const std::uint16_t h1=static_cast<std::uint16_t>(h0>>8); // second byte of the same pair
                const unsigned idx[4]={qs[0]|((h0<<8)&0x700u),qs[1]|((h0<<4)&0x700u),qs[2]|((h1<<8)&0x700u),qs[3]|((h1<<4)&0x700u)};
                const float dd[4]={(h0&0x08u)?-delta:delta,(h0&0x80u)?-delta:delta,(h1&0x08u)?-delta:delta,(h1&0x80u)?-delta:delta};
                for(unsigned l=0;l<2;++l){
                    const auto* grid=reinterpret_cast<const std::int8_t*>(&detail::iq1s_grid[idx[l]]);
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=dl1*(float(grid[j])+dd[l]);
                    out+=8;
                }
                for(unsigned l=2;l<4;++l){
                    const auto* grid=reinterpret_cast<const std::int8_t*>(&detail::iq1s_grid[idx[l]]);
                    for(unsigned j=0;j<8;++j)dst[b*256+out+j]=dl2*(float(grid[j])+dd[l]);
                    out+=8;
                }
                qs+=4;
            }
        }
        return true;
    }
    case Encoding::mxfp4: {
        // GGML MXFP4: E8M0 scale plus 16 packed 4-bit e2m1-doubled nibbles
        // (block_mxfp4 = { uint8_t e; uint8_t qs[16]; }, 17 B). The scale uses
        // exact GGML_E8M0_TO_FP32_HALF semantics; kvalues_mxfp4 is the shared
        // doubled-e2m1 table.
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*17;
            const float d=ggml_e8m0_to_fp32_half(p[0]);
            for(unsigned j=0;j<16;++j){
                dst[b*32+j]=d*float(kvalues_mxfp4[p[1+j]&15u]);
                dst[b*32+16+j]=d*float(kvalues_mxfp4[p[1+j]>>4]);
            }
        }
        return true;
    }
    case Encoding::rocmfp4: {
        // ROCmFP4 dual-scale (GGUF type 100, block_rocmfp4 = { qs[16]; e[2]; },
        // 18 B). Codebook10 levels; UE4M3 scale per 16-weight half.
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*18;
            const float d0=rocmfp4_ue4m3_to_fp32_half(p[16]);
            const float d1=rocmfp4_ue4m3_to_fp32_half(p[17]);
            for(unsigned j=0;j<16;++j){
                dst[b*32+j]=d0*float(kvalues_rocmfp4[p[j]&15u]);
                dst[b*32+16+j]=d1*float(kvalues_rocmfp4[p[j]>>4]);
            }
        }
        return true;
    }
    case Encoding::rocmfp4_fast: {
        // ROCmFP4 fast (GGUF type 101, block_rocmfp4_fast = { qs[16]; e; },
        // 17 B). One UE4M3 scale for the whole 32-weight block.
        if(n%32)return false;
        for(std::size_t b=0;b<n/32;++b){
            const auto* p=src+b*17;
            const float d=rocmfp4_ue4m3_to_fp32_half(p[16]);
            for(unsigned j=0;j<16;++j){
                dst[b*32+j]=d*float(kvalues_rocmfp4[p[j]&15u]);
                dst[b*32+16+j]=d*float(kvalues_rocmfp4[p[j]>>4]);
            }
        }
        return true;
    }
    case Encoding::ptq1_0: {
        // Prism PTQ1_0 (GGUF type 143, block_ptq1_0 = { qs[24]; qh[2]; f16 d; },
        // 28 B): the upstream TQ1_0 base-3 trit packing applied at group size
        // 128. The 24 qs bytes are staged as 16 then 8 bytes, each emitting
        // five planes; 2 qh bytes carry the last 8 values. Digit decode: q = byte*3^n
        // truncated to 8 bits, xi = (q*3)>>8, value = (xi-1)*d.
        if(n%128)return false;
        static constexpr unsigned pow3[6]={1,3,9,27,81,243};
        for(std::size_t b=0;b<n/128;++b){
            const auto* p=src+b*28;
            const float d=half_to_float(read16(p+26));
            const auto* qs=p; const auto* qh=p+24;
            auto digit=[&](std::uint8_t byte,unsigned k){
                const std::uint8_t q=static_cast<std::uint8_t>(byte*pow3[k]);
                return float(int(static_cast<unsigned>(q)*3u>>8)-1)*d;
            };
            unsigned out=0;
            for(unsigned width:{16u,8u}){
                for(unsigned nn=0;nn<5;++nn)for(unsigned m=0;m<width;++m)dst[b*128+out++]=digit(qs[m],nn);
                qs+=width;
            }
            for(unsigned nn=0;nn<4;++nn)for(unsigned j=0;j<2;++j)dst[b*128+out++]=digit(qh[j],nn);
        }
        return true;
    }
    case Encoding::ternary:
        if(n%4)return false;
        for(std::size_t i=0;i<n;++i){
            const unsigned code=(src[i/4]>>((i%4)*2))&3u;
            if(code==3)return false;
            dst[i]=(code==0?-1.0f:code==2?1.0f:0.0f)*scale;
        }
        return true;
    case Encoding::pq2_0: {
        // Prism PQ2_0 (GGUF type 142, block_pq2_0 = { qs[32]; f16 d; },
        // 34 B): 2-bit slots per weight at group size 128 (2.125 bpw). Same
        // TQ2_0 plane layout at half width: code c maps to (c-1)*d with
        // c in {0,1,2,3} -> {-d,0,+d,+2d}.
        if(n%128)return false;
        for(std::size_t b=0;b<n/128;++b){
            const auto* p=src+b*34; const float d=half_to_float(read16(p+32)); const auto* qs=p;
            unsigned out=0;
            for(unsigned j=0;j<32;j+=16)for(std::size_t l=0;l<4;++l)for(unsigned m=0;m<16;++m)
                dst[b*128+out++]=float(int((qs[j+m]>>(2*l))&3u)-1)*d;
        }
        return true;
    }
    case Encoding::signed_uniform: {
        const unsigned bits=f.bits;
        if(bits<1||bits>18||f.block_elements==0)return false;
        // Read only the bytes belonging to each value (never beyond the final
        // partial byte). This replaces a branch and bit test per encoded bit.
        std::size_t bit=0;
        const std::uint32_t mask=(1u<<bits)-1u;
        for(std::size_t i=0;i<n;++i,bit+=bits){
            const unsigned shift=static_cast<unsigned>(bit%8);
            const unsigned bytes=(shift+bits+7)/8;
            const auto* p=src+bit/8;
            std::uint32_t raw=p[0];
            if(bytes>1)raw|=std::uint32_t(p[1])<<8;
            if(bytes>2)raw|=std::uint32_t(p[2])<<16;
            if(bytes>3)raw|=std::uint32_t(p[3])<<24;
            raw=(raw>>shift)&mask;
            const std::int32_t signed_value=(raw&(1u<<(bits-1)))
                ?static_cast<std::int32_t>(raw|(~0u<<bits)):static_cast<std::int32_t>(raw);
            dst[i]=static_cast<float>(signed_value)*scale;
        }
        return true;
    }
    }
    return false;
}
std::size_t row_bytes(const Format& f,std::size_t columns) noexcept {
    auto blocks=[&](std::size_t block,std::size_t bytes)->std::size_t{
        if(columns%block)return 0;
        const auto n=columns/block;
        return n>std::numeric_limits<std::size_t>::max()/bytes?0:n*bytes;
    };
    switch(f.encoding){
    case Encoding::fp32:return columns>std::numeric_limits<std::size_t>::max()/4?0:columns*4;
    case Encoding::fp16:case Encoding::bf16:return columns>std::numeric_limits<std::size_t>::max()/2?0:columns*2;
    case Encoding::fp64:case Encoding::i64:return columns>std::numeric_limits<std::size_t>::max()/8?0:columns*8;
    case Encoding::fp8_e4m3:case Encoding::i8:return columns;
    case Encoding::i16:return columns>std::numeric_limits<std::size_t>::max()/2?0:columns*2;
    case Encoding::i32:return columns>std::numeric_limits<std::size_t>::max()/4?0:columns*4;
    case Encoding::q1_0:return blocks(128,18);
    case Encoding::q2_0:return blocks(64,18);
    case Encoding::q8_1:return blocks(32,36);
    case Encoding::q8_1_f32:return blocks(32,40);
    case Encoding::nvfp4:return blocks(64,36);
    case Encoding::q4_0:return blocks(32,18);
    case Encoding::q4_1:return blocks(32,20);
    case Encoding::q5_0:return blocks(32,22);
    case Encoding::q5_1:return blocks(32,24);
    case Encoding::q8_0:return blocks(32,34);
    case Encoding::q3_k:return blocks(256,110);
    case Encoding::q2_k:return blocks(256,84);
    case Encoding::q4_k:return blocks(256,144);
    case Encoding::q5_k:return blocks(256,176);
    case Encoding::q8_k:return blocks(256,292);
    case Encoding::iq1_s:return blocks(256,50);
    case Encoding::iq1_m:return blocks(256,56);
    case Encoding::iq2_xxs:return blocks(256,66);
    case Encoding::iq2_xs:return blocks(256,74);
    case Encoding::iq2_s:return blocks(256,82);
    case Encoding::iq3_xxs:return blocks(256,98);
    case Encoding::iq3_s:return blocks(256,110);
    case Encoding::iq4_xs:return blocks(256,136);
    case Encoding::mxfp4:return blocks(32,17);
    case Encoding::rocmfp4:return blocks(32,18);
    case Encoding::rocmfp4_fast:return blocks(32,17);
    case Encoding::ptq1_0:return blocks(128,28);
    case Encoding::pq2_0:return blocks(128,34);
    case Encoding::q6_k:return blocks(256,210);
    case Encoding::iq4_nl:return blocks(32,18);
    case Encoding::ternary:return columns>(std::numeric_limits<std::size_t>::max()-7)/2?0:(columns*2+7)/8;
    case Encoding::tq1_0:return blocks(256,54);
    case Encoding::tq2_0:return blocks(256,66);
    case Encoding::signed_uniform:return f.bits&&f.bits<=18&&columns<=(std::numeric_limits<std::size_t>::max()-7)/f.bits?(columns*f.bits+7)/8:0;
    }
    return 0;
}
#ifdef ZEN_HAS_AVX2_KERNELS
static bool iq_ptq_fast_enabled(){static const bool enabled=[](){const char* e=std::getenv("ZEN_CPU_FAST_IQ_PTQ");return !(e&&e[0]=='0');}();return enabled;}
static bool iq_ptq_kind(Encoding encoding,zen::NewQuantKind& kind){
    switch(encoding){
    case Encoding::ptq1_0:kind=zen::NewQuantKind::ptq1_0;return true;
    case Encoding::iq4_nl:kind=zen::NewQuantKind::iq4_nl;return true;
    case Encoding::iq4_xs:kind=zen::NewQuantKind::iq4_xs;return true;
    case Encoding::iq2_xxs:kind=zen::NewQuantKind::iq2_xxs;return true;
    case Encoding::iq2_xs:kind=zen::NewQuantKind::iq2_xs;return true;
    case Encoding::iq2_s:kind=zen::NewQuantKind::iq2_s;return true;
    case Encoding::iq3_xxs:kind=zen::NewQuantKind::iq3_xxs;return true;
    case Encoding::iq3_s:kind=zen::NewQuantKind::iq3_s;return true;
    case Encoding::iq1_s:kind=zen::NewQuantKind::iq1_s;return true;
    case Encoding::iq1_m:kind=zen::NewQuantKind::iq1_m;return true;
    default:return false;
    }
}
#endif
namespace { std::shared_ptr<std::vector<std::uint8_t>> ensure_gpu_q8(const Format& f,const std::uint8_t* w,std::size_t rows,std::size_t cols); }
bool gemv(const Format& f,const std::uint8_t*w,const float*x,float*y,
          std::size_t rows,std::size_t cols,float scale,unsigned requested_workers) {
    zen::diag::Scope trace("quant.gemv",zen::diag::Phase::compute);
    zen::diag::breadcrumb(300,static_cast<std::int64_t>(rows),static_cast<std::int64_t>(cols));
    if(!w||!x||!y||!rows||!cols||!std::isfinite(scale))return false;
    const auto rb=row_bytes(f,cols);if(!rb)return false;
#ifdef ZEN_HAS_D3D12
    if(d3d12_kquant_enabled() && (f.encoding==Encoding::q4_k||f.encoding==Encoding::q5_k) &&
       scale==1.0f && zen::d3d12::enabled()) {
        g_gemv_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        if(zen::d3d12::gemm_kquant(w,x,y,1,rows,cols,f.encoding==Encoding::q5_k)) {
            g_gemv_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed); return true;
        }
    }
    // GPU residency is keyed by the weight pointer, so the first token pays a
    // one-off upload and every later token reads VRAM instead of DDR4.
    if(f.encoding==Encoding::q8_0&&scale==1.0f&&zen::d3d12::enabled()){
        g_gemv_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        if(zen::d3d12::gemv_q8_0(w,x,y,rows,cols)){
            g_gemv_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);
            return true;
        }
    }
    static const bool gpu_q8_fallback_on_gemv=[](){const char* e=std::getenv("ZEN_GPU_Q8_FALLBACK");return e&&e[0]=='1';}();
    // Native Q1_0/Q6_K HLSL decoders (raw GGML blocks in VRAM, in-shader decode).
    // Default-on: exact dequant values (no Q8 requantization), so greedy parity
    // with the CPU path holds by construction up to fp summation order.
    if((f.encoding==Encoding::q1_0||f.encoding==Encoding::q6_k)&&scale==1.0f&&zen::d3d12::enabled()){
        g_gemv_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        const bool ok=f.encoding==Encoding::q1_0
            ?zen::d3d12::gemm_q1_0(w,x,y,1,rows,cols)
            :zen::d3d12::gemm_q6_k(w,x,y,1,rows,cols);
        if(ok){g_gemv_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);return true;}
    }
    if(gpu_q8_fallback_on_gemv&&(f.encoding==Encoding::q1_0||f.encoding==Encoding::q6_k)&&scale==1.0f&&zen::d3d12::enabled()){
        if(auto q8=ensure_gpu_q8(f,w,rows,cols)){
            g_gemv_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
            if(zen::d3d12::gemv_q8_0(q8->data(),x,y,rows,cols)){
                g_gemv_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);
                return true;
            }
        }
    }
#endif
#ifdef ZEN_HAS_HIP
    // GPU residency is keyed by the weight pointer, so the first token pays a
    // one-off upload and every later token reads VRAM instead of DDR4.
    if(f.encoding==Encoding::q8_0&&scale==1.0f&&zen::hip::enabled()&&
       zen::hip::gemv_q8_0(w,x,y,rows,cols))return true;
#endif
#ifdef ZEN_HAS_AVX2_KERNELS
    // Keep the previous dequantize-then-dot route available for A/B and
    // numerical triage; K-quant scales are embedded in each GGML block.
    static const bool kquant_gemv_enabled=[](){
        const char* e=std::getenv("ZEN_CPU_KQUANT_GEMV");
        return !(e&&e[0]=='0');
    }();
    if (kquant_gemv_enabled && (f.encoding==Encoding::q4_k || f.encoding==Encoding::q5_k) &&
        cols%256==0 && zen::cpu_has_avx2_fma()) {
        const bool q5=f.encoding==Encoding::q5_k;
        const unsigned workers=requested_workers ? requested_workers : zen::ResourceGovernor{}.current_policy().worker_threads;
        const unsigned count=(rows>=64 && workers>1) ? std::min<unsigned>(workers,static_cast<unsigned>(rows)) : 1;
        g_gemv_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        if(count==1)return zen::gemv_q4k_q5k_avx2(w,x,y,rows,cols,q5);
        std::atomic<bool> success{true};
        zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
            if(!zen::gemv_q4k_q5k_avx2(w+first*rb,x,y+first,last-first,cols,q5))success.store(false,std::memory_order_relaxed);
        });
        return success.load();
    }
    static const bool f16_gemv_enabled=[](){
        const char* e=std::getenv("ZEN_CPU_FAST_F16_GEMV");return !(e&&e[0]=='0');
    }();
    static const bool tq2_fast_enabled=[](){
        const char* e=std::getenv("ZEN_CPU_FAST_TQ2");return !(e&&e[0]=='0');
    }();
    if (((kquant_gemv_enabled && (f.encoding==Encoding::q6_k || f.encoding==Encoding::q3_k) && cols%256==0) ||
         (tq2_fast_enabled && f.encoding==Encoding::tq2_0 && cols%256==0) ||
         (f16_gemv_enabled && f.encoding==Encoding::fp16)) && zen::cpu_has_avx2_fma()) {
        const auto fn = f.encoding==Encoding::q6_k ? zen::gemv_q6k_avx2 :
                        f.encoding==Encoding::q3_k ? zen::gemv_q3k_avx2 :
                        f.encoding==Encoding::tq2_0 ? zen::gemv_tq2_avx2 : zen::gemv_f16_avx2;
        const unsigned workers=requested_workers ? requested_workers : zen::ResourceGovernor{}.current_policy().worker_threads;
        const unsigned count=(rows>=64 && workers>1) ? std::min<unsigned>(workers,static_cast<unsigned>(rows)) : 1;
        g_gemv_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        if(count==1)return fn(w,x,y,rows,cols);
        std::atomic<bool> success{true};
        zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
            if(!fn(w+first*rb,x,y+first,last-first,cols))success.store(false,std::memory_order_relaxed);
        });
        return success.load();
    }
    zen::NewQuantKind iq_kind{};
    if(iq_ptq_fast_enabled() && iq_ptq_kind(f.encoding,iq_kind) && zen::cpu_has_avx2_fma()){
        const unsigned workers=requested_workers?requested_workers:zen::ResourceGovernor{}.current_policy().worker_threads;
        const unsigned count=rows>=64&&workers>1?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
        g_gemv_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        if(count==1)return zen::gemv_new_quant_avx2(w,x,y,rows,cols,iq_kind);
        std::atomic<bool> ok{true};
        zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
            if(!zen::gemv_new_quant_avx2(w+first*rb,x,y+first,last-first,cols,iq_kind))ok.store(false,std::memory_order_relaxed);
        });
        return ok.load();
    }
    static const bool new_quant_fast=[](){const char* e=std::getenv("ZEN_CPU_FAST_NEWQUANT");return !(e&&e[0]=='0');}();
    if(new_quant_fast && (f.encoding==Encoding::q1_0||f.encoding==Encoding::q2_0||f.encoding==Encoding::q8_1||f.encoding==Encoding::q8_1_f32||f.encoding==Encoding::nvfp4||f.encoding==Encoding::fp8_e4m3) && zen::cpu_has_avx2_fma()){
        const auto kind=f.encoding==Encoding::q1_0?zen::NewQuantKind::q1_0:f.encoding==Encoding::q2_0?zen::NewQuantKind::q2_0:f.encoding==Encoding::q8_1?zen::NewQuantKind::q8_1:f.encoding==Encoding::q8_1_f32?zen::NewQuantKind::q8_1_f32:f.encoding==Encoding::nvfp4?zen::NewQuantKind::nvfp4:zen::NewQuantKind::f8_e4m3;
        const unsigned workers=requested_workers?requested_workers:zen::ResourceGovernor{}.current_policy().worker_threads;
        const unsigned count=rows>=64&&workers>1?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
        g_gemv_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        if(count==1)return zen::gemv_new_quant_avx2(w,x,y,rows,cols,kind);
        std::atomic<bool> ok{true};
        zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
            if(!zen::gemv_new_quant_avx2(w+first*rb,x,y+first,last-first,cols,kind))ok.store(false,std::memory_order_relaxed);
        });
        return ok.load();
    }
    if(f.encoding==Encoding::q8_0 && scale==1.0f && zen::cpu_has_avx2_fma()) {
        g_gemv_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        zen::ResourceGovernor governor;const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
        // Opt-in: quantising the activations to int8 before the row sweep changes
        // the arithmetic (and breaks the exact-parity GEMV test at small sizes).
        // Measured on Qwen3-4B Q8_0 CPU decode it is also slower than the fp32
        // activation path (1072 ms vs 925 ms for 8 tokens), because the weights,
        // not the activations, set the bandwidth. Default stays exact.
        static const bool use_int8 = [] {
            const char* e = std::getenv("ZEN_CPU_Q8_ACT");
            return e && e[0] == '1';
        }();
        if(use_int8){
            // Quantize activations once, then parallelize rows with pre-quantized data
            const std::size_t blocks = cols / 32;
            std::vector<std::int8_t> xq(blocks * 32);
            std::vector<float> xsc(blocks);
            for (std::size_t b = 0; b < blocks; ++b) {
                const float* xb = x + b * 32;
                float amax = 0.0f;
                for (unsigned i = 0; i < 32; ++i) {
                    const float a = std::fabs(xb[i]);
                    amax = a > amax ? a : amax;
                }
                const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = d > 0.0f ? 1.0f / d : 0.0f;
                xsc[b] = d;
                std::int8_t* qb = xq.data() + b * 32;
                for (unsigned i = 0; i < 32; ++i) {
                    float v = xb[i] * inv;
                    v = v > 127.0f ? 127.0f : (v < -127.0f ? -127.0f : v);
                    qb[i] = static_cast<std::int8_t>(std::lround(v));
                }
            }
            if(rows>=128&&workers>1){
                const unsigned count=std::min<unsigned>(workers,static_cast<unsigned>(rows));
                std::atomic<bool> success{true};
                zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
                    if(!zen::gemv_q8_0_avx2_int8_prequant(w+first*rb,xq.data(),xsc.data(),y+first,last-first,cols))success.store(false,std::memory_order_relaxed);
                });
                return success.load();
            }
            return zen::gemv_q8_0_avx2_int8_prequant(w,xq.data(),xsc.data(),y,rows,cols);
        }
        if(rows>=128&&workers>1){
            const unsigned count=std::min<unsigned>(workers,static_cast<unsigned>(rows));
            std::atomic<bool> success{true};
            zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
                if(!zen::gemv_q8_0_avx2(w+first*rb,x,y+first,last-first,cols))success.store(false,std::memory_order_relaxed);
            });
            return success.load();
        }
        return zen::gemv_q8_0_avx2(w,x,y,rows,cols);
    }
#endif
    g_gemv_routes.cpu_plain.fetch_add(1,std::memory_order_relaxed);
    zen::ResourceGovernor governor;const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
    const unsigned count=(rows>=64&&workers>1)?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
    std::atomic<bool> ok{true};
    auto work=[&](std::size_t first,std::size_t last){
        // Decode a row in one call, then perform one dot product. Besides
        // removing a format dispatch and horizontal reduction per block this
        // lets each decoder traverse its natural block layout without re-entry.
        std::vector<float> scratch(cols);
        [[maybe_unused]] const bool simd=
#ifdef ZEN_HAS_AVX2_KERNELS
            zen::cpu_has_avx2_fma();
#else
            false;
#endif
        for(std::size_t r=first;r<last&&ok.load(std::memory_order_relaxed);++r){
            if(!dequantize(f,w+r*rb,cols,scratch.data(),scale)){ok=false;break;}
#ifdef ZEN_HAS_AVX2_KERNELS
            if(simd){zen::gemv_avx2(scratch.data(),x,y+r,1,cols);continue;}
#endif
            double total=0.0;
            for(std::size_t c=0;c<cols;++c)total+=double(scratch[c])*x[c];
            y[r]=static_cast<float>(total);
        }
    };
    if(count==1){work(0,rows);return ok.load();}
    zen::ComputePool::instance().parallel_for(rows,count,work);
    return ok.load();
}
// ---------------------------------------------------------------------------
// Sequential K-block repack (Q8_0, candidate (a)). Env gates, panel-major
// layout, registry and row-parallel repacked dispatch live outside the
// AVX2 guard so they link in every build; the repacked kernel itself is
// AVX2-only and the parallel wrapper returns false without it (callers
// then fall back to the raw path). Layout constants (Kc=512, RB=64) are
// pinned and shared with kernels/avx2.cpp gemm_q8_0_kblk_repack_avx2 and
// the repack builder below, so a buffer built at load always matches the
// kernel that reads it regardless of ZEN_CPU_Q8_KC/RB sweeps of the raw
// K-blocked kernel.
bool q8_kblk_enabled() noexcept {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_CPU_Q8_KBLK");
        return !(e&&e[0]=='0');
    }();
    return v;
}
bool q8_repack_enabled() noexcept {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_CPU_Q8_REPACK_KBLK");
        return !(e&&e[0]=='0');
    }();
    return v;
}
bool q8_use_kblk(std::size_t tokens,std::size_t cols) noexcept {
    if(!q8_kblk_enabled())return false;
    if(tokens>std::numeric_limits<std::size_t>::max()/cols)return true;
    return (tokens*cols)>=131072;
}
namespace {
constexpr std::size_t kRepackKc=512, kRepackRB=64;
constexpr std::size_t kRepackBlocksPerPanel=kRepackKc/32; // 16
constexpr std::size_t kRepackPanelBytes=kRepackBlocksPerPanel*34; // 544
} // namespace
std::size_t repacked_q8_0_kblk_bytes(std::size_t rows,std::size_t columns) noexcept {
    if(!rows||!columns||columns%32)return 0;
    const std::size_t blocks_per_row=columns/32;
    const std::size_t n_kpanels=(blocks_per_row+kRepackBlocksPerPanel-1)/kRepackBlocksPerPanel;
    if(n_kpanels>std::numeric_limits<std::size_t>::max()/kRepackRB/kRepackBlocksPerPanel)return 0;
    const std::size_t num_rblocks=(rows+kRepackRB-1)/kRepackRB;
    if(num_rblocks>std::numeric_limits<std::size_t>::max()/n_kpanels/kRepackRB/kRepackBlocksPerPanel)return 0;
    const std::size_t total_blocks=num_rblocks*n_kpanels*kRepackRB*kRepackBlocksPerPanel;
    if(total_blocks>std::numeric_limits<std::size_t>::max()/34)return 0;
    return total_blocks*34;
}
std::vector<std::uint8_t> repack_q8_0_kblk(const std::uint8_t* weights,
                                            std::size_t rows, std::size_t columns) {
    std::vector<std::uint8_t> out;
    if(!weights||!rows||!columns||columns%32)return out;
    const std::size_t bytes=repacked_q8_0_kblk_bytes(rows,columns);
    if(!bytes)return out;
    out.assign(bytes,0);
    const std::size_t blocks_per_row=columns/32;
    const std::size_t n_kpanels=(blocks_per_row+kRepackBlocksPerPanel-1)/kRepackBlocksPerPanel;
    const std::size_t row_bytes=blocks_per_row*34;
    for(std::size_t r=0;r<rows;++r){
        const std::size_t rblock=r/kRepackRB;
        const std::size_t row_in=r%kRepackRB;
        const std::uint8_t* src_row=weights+r*row_bytes;
        for(std::size_t cblk=0;cblk<blocks_per_row;++cblk){
            const std::size_t kpanel=cblk/kRepackBlocksPerPanel;
            const std::size_t blk_in=cblk%kRepackBlocksPerPanel;
            const std::size_t dst_block=((rblock*n_kpanels+kpanel)*kRepackRB+row_in)*kRepackBlocksPerPanel+blk_in;
            std::memcpy(out.data()+dst_block*34,src_row+cblk*34,34);
        }
    }
    return out;
}
namespace {
struct RepackEntry {
    std::shared_ptr<std::vector<std::uint8_t>> buf;
    std::size_t rows=0, cols=0;
};
std::mutex g_repack_mutex;
std::unordered_map<const std::uint8_t*,RepackEntry> g_repack_registry;
// Dequant-to-Q8 GPU fallback cache: converts Q1_0/Q6_K weights to Q8_0 once
// per weight pointer so the existing Q8_0 HLSL kernels can run them on GPU
// (submits>0) instead of falling back to CPU (submits=0). Size-neutral:
// Q1_0 18B/128 vs Q8_0 34B/32 (~1.1B/param both).
std::mutex g_gpu_q8_mutex;
std::unordered_map<const std::uint8_t*,RepackEntry> g_gpu_q8_registry;
std::shared_ptr<std::vector<std::uint8_t>> ensure_gpu_q8(const Format& f,const std::uint8_t* w,std::size_t rows,std::size_t cols){
    {
        std::lock_guard<std::mutex> lock(g_gpu_q8_mutex);
        auto it=g_gpu_q8_registry.find(w);
        if(it!=g_gpu_q8_registry.end()&&it->second.rows==rows&&it->second.cols==cols)return it->second.buf;
    }
    auto packed=to_q8_0_blocks(f,w,rows,cols);
    if(packed.empty())return nullptr;
    auto buf=std::make_shared<std::vector<std::uint8_t>>(std::move(packed));
    std::lock_guard<std::mutex> lock(g_gpu_q8_mutex);
    auto it=g_gpu_q8_registry.find(w);
    if(it!=g_gpu_q8_registry.end()&&it->second.rows==rows&&it->second.cols==cols)return it->second.buf;
    g_gpu_q8_registry[w]=RepackEntry{buf,rows,cols};
    return buf;
}
} // namespace
std::vector<std::uint8_t> to_q8_0_blocks(const Format& f,const std::uint8_t* w,
                                         std::size_t rows,std::size_t cols){
    if(!w||!rows||!cols||cols%32)return {};
    const auto rb=row_bytes(f,cols);if(!rb)return {};
    const auto q8rb=(cols/32)*34;
    std::vector<std::uint8_t> buf(rows*q8rb);
    // Parallel dequant: rows are independent (Bonsai is 800+ tensors; a
    // serial conversion of the whole 3.8GB took >2min and hung DX runs).
    std::atomic<bool> ok{true};
    const unsigned conv_workers=std::max(1u,zen::ResourceGovernor{}.current_policy().worker_threads);
    const unsigned conv_count=(rows>=64&&conv_workers>1)?std::min<unsigned>(conv_workers,static_cast<unsigned>(rows)):1u;
    auto conv_body=[&](std::size_t rfirst,std::size_t rlast){
        std::vector<float> row(cols);
        for(std::size_t r=rfirst;r<rlast&&ok.load(std::memory_order_relaxed);++r){
        if(!dequantize(f,w+r*rb,cols,row.data(),1.0f)){ok.store(false,std::memory_order_relaxed);break;}
        std::uint8_t* dst=buf.data()+r*q8rb;
        for(std::size_t b=0;b<cols/32;++b){
            float mx=0.0f;
            for(unsigned j=0;j<32;++j)mx=std::max(mx,std::fabs(row[b*32+j]));
            const float scale=mx>0.0f?mx/127.0f:0.0f;
            const std::uint16_t h=float_to_half(scale);
            dst[b*34]=static_cast<std::uint8_t>(h&0xff);dst[b*34+1]=static_cast<std::uint8_t>((h>>8)&0xff);
            const float inv=scale>0.0f?1.0f/scale:0.0f;
            for(unsigned j=0;j<32;++j){
                long v=std::lround(row[b*32+j]*inv);
                v=std::max<long>(-127,std::min<long>(127,v));
                dst[b*34+2+j]=static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
            }
        }
        }
    };
    if(conv_count>1)zen::ComputePool::instance().parallel_for(rows,conv_count,conv_body);
    else conv_body(0,rows);
    if(!ok.load())return {};
    return buf;
}
void register_q8_repack(const std::uint8_t* raw, std::size_t rows, std::size_t cols,
                        std::vector<std::uint8_t> packed) {
    if(!raw||!rows||!cols||packed.empty())return;
    auto entry=std::make_shared<std::vector<std::uint8_t>>(std::move(packed));
    std::lock_guard<std::mutex> lock(g_repack_mutex);
    g_repack_registry[raw]=RepackEntry{std::move(entry),rows,cols};
}
bool gemm_q8_0_kblk_repack_parallel(const std::uint8_t* repacked, const float* input,
                                    float* output, std::size_t tokens, std::size_t rows,
                                    std::size_t cols, unsigned requested_workers) {
    if(!repacked||!input||!output||!tokens||!rows||!cols||cols%32)return false;
#ifdef ZEN_HAS_AVX2_KERNELS
    if(!zen::cpu_has_avx2_fma())return false;
    zen::ResourceGovernor governor;
    const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
    const unsigned count=(rows>=32&&workers>1)?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
    if(count<=1)return zen::gemm_q8_0_kblk_repack_avx2(repacked,0,input,output,tokens,rows,cols,rows);
    std::atomic<bool> success{true};
    zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
        if(!zen::gemm_q8_0_kblk_repack_avx2(repacked,first,input,output+first,tokens,last-first,cols,rows))
            success.store(false,std::memory_order_relaxed);
    });
    return success.load();
#else
    (void)requested_workers;
    return false;
#endif
}
#ifdef ZEN_HAS_AVX2_KERNELS
// Priority 1: K-blocked Q8_0 GEMM switch (opt-in, default off).
// ZEN_CPU_Q8_KBLK=1 enables the K-blocked kernel; any other value
// (including unset) restores the legacy gemm_q8_0_avx2 unconditionally.
// The fp32 parity path is preserved in both routes -- the K-blocked
// kernel keeps __m256 partials through the K loop, unlike the opt-in
// int8 path. Even with the switch on, small activations stay on the
// legacy kernel: K-blocking pays partial-panel traffic that only
// amortises when the activation matrix no longer fits L2. Measured on
// this machine (bench, reps=10, warm L3): T=32,K=2048 (T*K=65536,
// 256 KiB) legacy wins (Q/O 0.86->1.04 ms, K/V 0.46->0.77 ms);
// T=171,K=8192 (1.4M, 5.6 MiB) K-blocked wins by ~15-20%.
// The 131072-element (512 KiB) threshold keeps the model's Q/K/V/O on
// the legacy kernel while the FFN gate/up/down at prefill lengths take
// the blocked path when the switch is on.
// Why default off? At model level the blocked path is slower despite the
// micro wins: Llama-3.2-1B CPU prefill T=128 legacy ~631-653 ms vs
// KBLK=1 ~737-765 ms (cold), warm ~587 vs ~622 ms; T=171 similar.
// Micro weights fit L3 (17 MB per FFN matrix, reused across reps) while
// the model's 1.3 GB weights stream from RAM/page cache, and the blocked
// weight-panel reads are strided across rows (vs legacy sequential rows)
// so hardware prefetch suffers. Opt-in lets the micro win be used where
// weights are resident (e.g. repeated same-shape GEMMs) without
// regressing end-to-end prefill. A sequential weight-packing variant is
// the follow-up if this is revisited.
// Software-prefetch follow-up (tried, did not recover): gemm_q8_0_kblk_avx2
// now issues _mm_prefetch for the next row-tile's weight panel while the
// current tile's token FMAs run (one site, kernels/avx2.cpp). Interleaved
// model A/B (Llama-3.2-1B, RMS AVX2 on in both arms, best-of runs):
// T=128 legacy 620 ms/207 tok/s vs KBLK+prefetch 662 ms/193 tok/s;
// T=171 legacy 840 ms/203 tok/s vs KBLK+prefetch 897 ms/191 tok/s --
// i.e. KBLK still ~7% slower than legacy end-to-end (micro stays a win:
// down T=171 10.6 ms vs legacy 11.6 ms, bit-identical). The prefetch
// distance is one full row-tile of token compute, during which the
// [tokens, Kc] activation panel (256 KiB at T=128) streams through L2
// and evicts the prefetched weight lines, so the lines are re-fetched
// on demand from RAM anyway. Root cause remains the strided weight
// pattern: consecutive row panels are row_bytes apart (8.7 KiB at
// K=8192) vs legacy sequential rows, and only a sequential packing
// (or a short-distance prefetch inside the dequant loop itself) fixes
// that. KBLK therefore stays opt-in (default off); the prefetch is kept
// inside the opt-in kernel only, where it is ~neutral on resident
// weights, and is not a reason to enable KBLK by default.
// (duplicate static q8_kblk_enabled/q8_use_kblk removed: the header declares
// these as zen::quant::q8_kblk_enabled/q8_use_kblk noexcept and the correct
// definitions live near line 883; the static copies here caused C2382.)
// ZI-P5: route batched Q8_0 prefill through the register-blocked GEMM kernel
// (one weight vector feeds eight token accumulators) over a row-parallel split.
static bool gemm_q8_0_parallel(const std::uint8_t* w,const float* input,float* output,
                               std::size_t tokens,std::size_t rows,std::size_t cols,
                               std::size_t rb,unsigned requested_workers){
    zen::ResourceGovernor governor;
    const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
    const unsigned count=(rows>=32&&workers>1)?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
    if(q8_use_kblk(tokens,cols)){
        if(count<=1)return zen::gemm_q8_0_kblk_avx2(w,input,output,tokens,rows,cols,rows);
        std::atomic<bool> success{true};
        zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
            if(!zen::gemm_q8_0_kblk_avx2(w+first*rb,input,output+first,tokens,last-first,cols,rows))
                success.store(false,std::memory_order_relaxed);
        });
        return success.load();
    }
    if(count<=1)return zen::gemm_q8_0_avx2(w,input,output,tokens,rows,cols,rows);
    std::atomic<bool> success{true};
    zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
        if(!zen::gemm_q8_0_avx2(w+first*rb,input,output+first,tokens,last-first,cols,rows))
            success.store(false,std::memory_order_relaxed);
    });
    return success.load();
}
// Non-Q8 K-blocked GEMM uses the same row-parallel shape as Q8 and is
// counted under cpu_avx2. F16/Q3_K/Q4_K/Q5_K/BF16/TQ2_0 are enabled unless their respective
// ZEN_CPU_FAST_* variable starts with 0. Q6_K is ungated; IQ uses generic GEMM.
static bool f16_fast_enabled() {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_CPU_FAST_F16");
        return !(e&&e[0]=='0');
    }();
    return v;
}
static bool q4k_fast_enabled() {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_CPU_FAST_Q4K");
        return !(e&&e[0]=='0');
    }();
    return v;
}
static bool q5k_fast_enabled() {
    static const bool v=[](){const char* e=std::getenv("ZEN_CPU_FAST_Q5K");return !(e&&e[0]=='0');}();
    return v;
}
static bool q3k_fast_enabled() {
    static const bool v=[](){const char* e=std::getenv("ZEN_CPU_FAST_Q3K");return !(e&&e[0]=='0');}();
    return v;
}
static bool tq2_gemm_fast_enabled() {
    static const bool v=[](){const char* e=std::getenv("ZEN_CPU_FAST_TQ2");return !(e&&e[0]=='0');}();
    return v;
}
static bool bf16_fast_enabled() {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_CPU_FAST_BF16");
        return !(e&&e[0]=='0');
    }();
    return v;
}
static bool gemm_fast_parallel(bool (*fn)(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t),
                               const std::uint8_t* w,const float* input,float* output,
                               std::size_t tokens,std::size_t rows,std::size_t cols,
                               std::size_t rb,unsigned requested_workers){
    zen::ResourceGovernor governor;
    const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
    const unsigned count=(rows>=32&&workers>1)?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
    if(count<=1)return fn(w,input,output,tokens,rows,cols,rows);
    std::atomic<bool> success{true};
    zen::ComputePool::instance().parallel_for(rows,count,[&](std::size_t first,std::size_t last){
        if(!fn(w+first*rb,input,output+first,tokens,last-first,cols,rows))
            success.store(false,std::memory_order_relaxed);
    });
    return success.load();
}
#endif
bool gemv_batch(const Format& format,const std::uint8_t* const* weights,const float* input,
                float* const* outputs,const std::size_t* rows,std::size_t columns,
                std::size_t count,float scale,unsigned workers,
                const float* const* inputs){
    if(!weights||!outputs||!rows||!count)return false;
    if(!input&&!inputs)return false;
    const auto in_at=[&](std::size_t i){const float* v=inputs?inputs[i]:nullptr;return v?v:input;};
#ifdef ZEN_HAS_D3D12
    if(format.encoding==Encoding::q8_0&&scale==1.0f&&count>1&&count<=zen::d3d12::kMaxBatch&&
       zen::d3d12::enabled()){
        zen::d3d12::GemvTask tasks[zen::d3d12::kMaxBatch];
        bool ready=true;
        for(std::size_t i=0;i<count;++i){
            if(!weights[i]){ready=false;break;}
            tasks[i]={weights[i],outputs[i],rows[i],columns,in_at(i)};
        }
        if(ready&&zen::d3d12::gemv_q8_0_batch(input,tasks,count))return true;
    }
#endif
#ifdef ZEN_HAS_HIP
    if(format.encoding==Encoding::q8_0&&scale==1.0f&&count>1&&count<=zen::hip::kMaxBatch&&
       zen::hip::enabled()){
        zen::hip::GemvTask tasks[zen::hip::kMaxBatch];
        bool ready=true;
        for(std::size_t i=0;i<count;++i){
            if(!weights[i]){ready=false;break;}
            tasks[i]={weights[i],outputs[i],rows[i],columns};
        }
        if(ready&&zen::hip::gemv_q8_0_batch(input,tasks,count))return true;
    }
#endif
    // CPU fused batch (A3): one parallel_for over the concatenated rows of
    // all projections. The naive per-weight loop dispatched one
    // ComputePool handoff per projection (≈250/token), mostly waking
    // spinning workers. Same kernels, same outputs — fewer syncs.
    if(format.encoding==Encoding::q8_0&&scale==1.0f&&count>1&&zen::cpu_has_avx2_fma()){
        zen::ResourceGovernor governor;
        const unsigned wreq=workers?workers:governor.current_policy().worker_threads;
        std::size_t total=0;for(std::size_t i=0;i<count;++i){if(!weights[i]||!rows[i]){total=0;break;}total+=rows[i];}
        if(total>=64&&wreq>1&&columns%32==0){
            const auto rb=(columns/32)*34; // matches gemv_q8_0_avx2 row_bytes
            const unsigned cnt=std::min<unsigned>(wreq,static_cast<unsigned>(total));
            std::atomic<bool> ok{true};
            // Prefix sums of row counts so a global row maps to its weight slice.
            std::size_t* offs=new std::size_t[count];std::size_t acc=0;
            for(std::size_t i=0;i<count;++i){offs[i]=acc;acc+=rows[i];}
            zen::ComputePool::instance().parallel_for(total,cnt,[&](std::size_t first,std::size_t last){
                std::size_t i=0;
                while(i<count&&offs[i]+rows[i]<=first)++i; // skip completed slices
                for(std::size_t g=first;g<last&&ok.load(std::memory_order_relaxed);){
                    while(g>=offs[i]+rows[i])++i; // advance source slice
                    const std::size_t local=g-offs[i];
                    const std::size_t take=std::min<std::size_t>(last-g,rows[i]-local);
                    if(!zen::gemv_q8_0_avx2(weights[i]+local*rb,in_at(i),outputs[i]+local,take,columns))ok.store(false,std::memory_order_relaxed);
                    g+=take;
                }
            });
            delete[] offs;
            return ok.load();
        }
    }
    for(std::size_t i=0;i<count;++i)
        if(!gemv(format,weights[i],in_at(i),outputs[i],rows[i],columns,scale,workers))return false;
    return true;
}
// Batched prefill GEMM submission is default ON (ZEN_D3D12_BATCH=0 opts out):
// one fence for QKV/gate-up groups, ~+5% prefill on Qwen3-4B, bit-identical
// outputs verified. The batch path has no DP4A variant, so with
// ZEN_D3D12_DP4A=1 the batch attempt is skipped and the caller falls back
// to the single path (which does honour DP4A).
#if defined(ZEN_HAS_D3D12)
static bool d3d12_batch_enabled() {
    static const bool v=[](){
        const char* e=std::getenv("ZEN_D3D12_BATCH");
        return !(e&&e[0]=='0');
    }();
    return v;
}
static bool dp4a_enabled_for_batch() {
    const char* e=std::getenv("ZEN_D3D12_DP4A");
    return (e&&e[0]=='1');
}
#endif
bool gemm_batch(const Format& format,const std::uint8_t* const* weights,const float* input,
                float* const* outputs,const std::size_t* rows,std::size_t tokens,
                std::size_t columns,std::size_t count,float scale,unsigned workers){
    zen::diag::Scope trace("quant.gemm_batch",zen::diag::Phase::compute);
    zen::diag::breadcrumb(301,static_cast<std::int64_t>(tokens*columns),static_cast<std::int64_t>(count));
    if(!weights||!input||!outputs||!rows||!count||!tokens||!columns)return false;
    #ifdef ZEN_HAS_D3D12
    if(d3d12_batch_enabled()&&!dp4a_enabled_for_batch()&&
       format.encoding==Encoding::q8_0&&scale==1.0f&&count>1&&count<=zen::d3d12::kMaxBatch&&
       zen::d3d12::enabled()){
        zen::d3d12::GemmTask tasks[zen::d3d12::kMaxBatch];
        bool ready=true;
        for(std::size_t i=0;i<count;++i){
            if(!weights[i]||!outputs[i]||!rows[i]){ready=false;break;}
            tasks[i]={weights[i],outputs[i],rows[i]};
        }
        if(ready){
            g_gemm_routes.gpu_try.fetch_add(count,std::memory_order_relaxed);
            if(zen::d3d12::gemm_q8_0_batch(input,tasks,count,tokens,columns)){
                g_gemm_routes.gpu_ok.fetch_add(count,std::memory_order_relaxed);
                return true;
            }
        }
    }
    #endif
    // No GPU batch (gate off, HIP-only build, non-Q8_0, DP4A, or backend
    // declined): run the ordinary single-gemm path, which itself tries the
    // GPU single submission and then the AVX2/generic CPU kernels. Same
    // kernels, only the wrapper differs, so results are unchanged.
    (void)workers;
    for(std::size_t i=0;i<count;++i)
        if(!gemm(format,weights[i],input,outputs[i],tokens,rows[i],columns,scale,workers))return false;
    return true;
}
bool ffn_gemv(const Format& gate_format,const std::uint8_t* gate_weights,
              const Format& up_format,const std::uint8_t* up_weights,
              const Format& down_format,const std::uint8_t* down_weights,
              const float* input,float* output,std::size_t ffn_rows,
              std::size_t columns,std::size_t output_rows) {
#ifdef ZEN_HAS_D3D12
    if(gate_format.encoding==Encoding::q8_0&&up_format.encoding==Encoding::q8_0&&
       down_format.encoding==Encoding::q8_0&&zen::d3d12::enabled()&&
       zen::d3d12::gemv_q8_0_ffn(gate_weights,up_weights,down_weights,input,output,
                                 ffn_rows,columns,output_rows))return true;
#endif
#ifdef ZEN_HAS_HIP
    if(gate_format.encoding==Encoding::q8_0&&up_format.encoding==Encoding::q8_0&&
       down_format.encoding==Encoding::q8_0&&zen::hip::enabled()&&
       zen::hip::gemv_q8_0_ffn(gate_weights,up_weights,down_weights,input,output,
                               ffn_rows,columns,output_rows))return true;
#endif
    // Neither GPU backend took the FFN, or neither is compiled in: the caller falls
    // back to three separate gemv calls.
    (void)gate_format;(void)gate_weights;(void)up_format;(void)up_weights;
    (void)down_format;(void)down_weights;(void)input;(void)output;
    (void)ffn_rows;(void)columns;(void)output_rows;
    return false;
}

bool ffn_residual_fused(const Format& attn_output_format,const std::uint8_t* attn_output_weights,
                        const Format& gate_format,const std::uint8_t* gate_weights,
                        const Format& up_format,const std::uint8_t* up_weights,
                        const Format& down_format,const std::uint8_t* down_weights,
                        const float* norm_weight,const float* x,const float* attn_out,
                        float* output,std::size_t hidden,std::size_t attn_width,
                        std::size_t ffn_rows,float epsilon) {
    if(!attn_output_weights||!gate_weights||!up_weights||!down_weights||!norm_weight||
       !x||!attn_out||!output)return false;
#ifdef ZEN_HAS_D3D12
    // ZEN_D3D12_FUSE_FFN=0 restores the separate operations, which keeps the fused
    // path easy to A/B and gives a way to back out per model without a rebuild.
    static const bool fuse_enabled=[](){
        const char* v=std::getenv("ZEN_D3D12_FUSE_FFN");
        return !(v&&v[0]=='0');
    }();
    if(fuse_enabled&&
       attn_output_format.encoding==Encoding::q8_0&&gate_format.encoding==Encoding::q8_0&&
       up_format.encoding==Encoding::q8_0&&down_format.encoding==Encoding::q8_0&&
       zen::d3d12::enabled()&&
       zen::d3d12::ffn_residual_fused(attn_output_weights,gate_weights,up_weights,down_weights,
                                      norm_weight,x,attn_out,output,hidden,attn_width,
                                      ffn_rows,epsilon))return true;
#endif
    // No backend took the fused half: the caller runs the matvec, add, norm and FFN
    // as separate operations.
    (void)attn_output_format;(void)attn_output_weights;
    (void)gate_format;(void)gate_weights;(void)up_format;(void)up_weights;
    (void)down_format;(void)down_weights;(void)norm_weight;(void)x;(void)attn_out;
    (void)output;(void)hidden;(void)attn_width;(void)ffn_rows;(void)epsilon;
    return false;
}

bool gemm(const Format& f,const std::uint8_t*w,const float*input,float*output,
          std::size_t tokens,std::size_t rows,std::size_t cols,float scale,unsigned requested_workers){
    zen::diag::Scope trace("quant.gemm",zen::diag::Phase::compute);
    if(!w||!input||!output||!tokens||!rows||!cols||!std::isfinite(scale))return false;
    const auto rb=row_bytes(f,cols);if(!rb)return false;
#ifdef ZEN_HAS_D3D12
    if(d3d12_kquant_enabled() && (f.encoding==Encoding::q4_k||f.encoding==Encoding::q5_k) &&
       scale==1.0f && zen::d3d12::enabled()) {
        g_gemm_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        if(zen::d3d12::gemm_kquant(w,input,output,tokens,rows,cols,f.encoding==Encoding::q5_k)) {
            g_gemm_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed); return true;
        }
    }
    if(f.encoding==Encoding::q8_0&&scale==1.0f&&zen::d3d12::enabled()){
        g_gemm_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        if(zen::d3d12::gemm_q8_0(w,input,output,tokens,rows,cols)){
            g_gemm_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);
            return true;
        }
    }
    // Native Q1_0/Q6_K HLSL decoders (prefill too, not just decode).
    if((f.encoding==Encoding::q1_0||f.encoding==Encoding::q6_k)&&scale==1.0f&&zen::d3d12::enabled()){
        g_gemm_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
        const bool ok=f.encoding==Encoding::q1_0
            ?zen::d3d12::gemm_q1_0(w,input,output,tokens,rows,cols)
            :zen::d3d12::gemm_q6_k(w,input,output,tokens,rows,cols);
        if(ok){g_gemm_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);return true;}
    }
    static const bool gpu_q8_fallback_on=[](){const char* e=std::getenv("ZEN_GPU_Q8_FALLBACK");return e&&e[0]=='1';}();
    if(gpu_q8_fallback_on&&(f.encoding==Encoding::q1_0||f.encoding==Encoding::q6_k)&&scale==1.0f&&zen::d3d12::enabled()){
        // Opt-in (ZEN_GPU_Q8_FALLBACK=1): convert once to cached Q8_0 and run
        // the existing Q8_0 kernels. Cold prefill pays the conversion
        // (Bonsai 27B: 26s) so default stays CPU fallback (1.6s); warm
        // server runs amortise it. Native Q1_0/Q6_K HLSL is the real fix.
        if(auto q8=ensure_gpu_q8(f,w,rows,cols)){
            g_gemm_routes.gpu_try.fetch_add(1,std::memory_order_relaxed);
            if(zen::d3d12::gemm_q8_0(q8->data(),input,output,tokens,rows,cols)){
                g_gemm_routes.gpu_ok.fetch_add(1,std::memory_order_relaxed);
                return true;
            }
        }
    }
#endif
#ifdef ZEN_HAS_HIP
    if(f.encoding==Encoding::q8_0&&scale==1.0f&&zen::hip::enabled()&&
       zen::hip::gemm_q8_0(w,input,output,tokens,rows,cols))return true;
#endif
#ifdef ZEN_HAS_AVX2_KERNELS
    if(f.encoding==Encoding::q8_0&&scale==1.0f&&tokens>=2&&zen::cpu_has_avx2_fma()){
        // Sequential repack: when ZEN_CPU_Q8_REPACK_KBLK=1 and the K-block
        // threshold is met, a load-time repack registered for this raw
        // pointer takes the K-blocked GEMM instead of the strided raw one.
        // GPU paths above are tried first, so a repacked CPU buffer can
        // never preempt a working GPU dispatch.
        if(q8_repack_enabled()&&q8_use_kblk(tokens,cols)){
            std::shared_ptr<std::vector<std::uint8_t>> rp;
            {
                std::lock_guard<std::mutex> lock(g_repack_mutex);
                auto it=g_repack_registry.find(w);
                if(it!=g_repack_registry.end()&&it->second.rows==rows&&it->second.cols==cols)
                    rp=it->second.buf;
            }
            if(rp&&!rp->empty()){
                g_gemm_routes.cpu_kblk.fetch_add(1,std::memory_order_relaxed);
                if(gemm_q8_0_kblk_repack_parallel(rp->data(),input,output,tokens,rows,cols,requested_workers))
                    return true;
            }
        }
        if(q8_use_kblk(tokens,cols)) g_gemm_routes.cpu_kblk.fetch_add(1,std::memory_order_relaxed);
        else g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
        if(gemm_q8_0_parallel(w,input,output,tokens,rows,cols,rb,requested_workers))return true;
    }
    if(tokens>=2&&iq_ptq_fast_enabled()&&zen::cpu_has_avx2_fma()){
        auto fn=f.encoding==Encoding::ptq1_0?zen::gemm_ptq1_0_kblk_avx2:
                f.encoding==Encoding::iq4_nl?zen::gemm_iq4_nl_kblk_avx2:
                f.encoding==Encoding::iq4_xs?zen::gemm_iq4_xs_kblk_avx2:
                f.encoding==Encoding::iq2_xxs?zen::gemm_iq2_xxs_kblk_avx2:
                f.encoding==Encoding::iq2_xs?zen::gemm_iq2_xs_kblk_avx2:
                f.encoding==Encoding::iq2_s?zen::gemm_iq2_s_kblk_avx2:
                f.encoding==Encoding::iq3_xxs?zen::gemm_iq3_xxs_kblk_avx2:
                f.encoding==Encoding::iq3_s?zen::gemm_iq3_s_kblk_avx2:
                f.encoding==Encoding::iq1_s?zen::gemm_iq1_s_kblk_avx2:
                f.encoding==Encoding::iq1_m?zen::gemm_iq1_m_kblk_avx2:nullptr;
        if(fn){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(fn,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
    }
    static const bool new_quant_fast=[](){const char* e=std::getenv("ZEN_CPU_FAST_NEWQUANT");return !(e&&e[0]=='0');}();
    if(tokens>=2&&new_quant_fast&&zen::cpu_has_avx2_fma()){
        auto fn=f.encoding==Encoding::q1_0?zen::gemm_q1_0_kblk_avx2:
                f.encoding==Encoding::q2_0?zen::gemm_q2_0_kblk_avx2:
                f.encoding==Encoding::q8_1?zen::gemm_q8_1_kblk_avx2:
                f.encoding==Encoding::q8_1_f32?zen::gemm_q8_1_f32_kblk_avx2:
                f.encoding==Encoding::nvfp4?zen::gemm_nvfp4_kblk_avx2:
                f.encoding==Encoding::fp8_e4m3&&cols%8==0?zen::gemm_f8_e4m3_kblk_avx2:nullptr;
        if(fn){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(fn,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
    }
    // Non-Q8 fast paths fall back to generic GEMM if the gate, shape, or
    // kernel fails. Q6_K is ungated.
    if(tokens>=2&&zen::cpu_has_avx2_fma()&&cols%32==0){
        if(f.encoding==Encoding::fp16&&f16_fast_enabled()){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_f16_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::q4_k&&q4k_fast_enabled()&&cols%256==0){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_q4k_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::q5_k&&q5k_fast_enabled()&&cols%256==0){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_q5k_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::q3_k&&q3k_fast_enabled()&&cols%256==0){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_q3k_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::tq2_0&&tq2_gemm_fast_enabled()&&cols%256==0){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_tq2_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::bf16&&bf16_fast_enabled()){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_bf16_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
        if(f.encoding==Encoding::q6_k&&cols%256==0){
            g_gemm_routes.cpu_avx2.fetch_add(1,std::memory_order_relaxed);
            if(gemm_fast_parallel(zen::gemm_q6k_kblk_avx2,w,input,output,tokens,rows,cols,rb,requested_workers))return true;
        }
    }
#endif
    g_gemm_routes.cpu_plain.fetch_add(1,std::memory_order_relaxed);
    zen::ResourceGovernor governor;const unsigned workers=requested_workers?requested_workers:governor.current_policy().worker_threads;
    const unsigned count=(rows>=32&&workers>1)?std::min<unsigned>(workers,static_cast<unsigned>(rows)):1;
    std::atomic<bool> ok{true};
    auto work=[&](std::size_t first,std::size_t last){
        // ZI-P1: dequantise the whole row once, then run T full-row dots from the
        // row buffer. The previous structure ran T x (cols/block) block-sized dots,
        // each paying a horizontal reduction and an output read-modify-write, which
        // made batched prefill slower than T separate GEMVs (see core_tests ZI-P1).
        // The row buffer stays cache-resident across the T dots, so dequantisation
        // is amortised over tokens exactly once per row.
        std::vector<float> rowbuf(cols);[[maybe_unused]] const bool simd=
#ifdef ZEN_HAS_AVX2_KERNELS
            zen::cpu_has_avx2_fma();
#else
            false;
#endif
        for(std::size_t r=first;r<last&&ok.load(std::memory_order_relaxed);++r){
            if(!dequantize(f,w+r*rb,cols,rowbuf.data(),scale)){ok=false;return;}
            for(std::size_t t=0;t<tokens;++t){float*y=output+t*rows+r;const float*x=input+t*cols;
#ifdef ZEN_HAS_AVX2_KERNELS
                if(simd){zen::gemv_avx2(rowbuf.data(),x,y,1,cols);continue;}
#endif
                double sum=0;for(std::size_t c=0;c<cols;++c)sum+=double(rowbuf[c])*x[c];*y=static_cast<float>(sum);
            }
        }
    };
    if(count==1){work(0,rows);return ok.load();}
    zen::ComputePool::instance().parallel_for(rows,count,work);
    return ok.load();
}

}
