// Minimal deterministic attention probe, split by stage so a failure names the
// component instead of the whole block.
//
// stage 1  one head, one key, identity rope          -> checks attention alone
// stage 2  two keys appended straight into the cache -> checks the read path
//          with a uniform softmax, then the full attention_block write path
#include "zen/d3d12_backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

namespace zen::d3d12 {
bool debug_read_kv(std::size_t layer, float* k, float* v) noexcept;
}

namespace {

constexpr std::size_t kCtx = 8;
constexpr std::size_t kDim = 4;

void dump_cache() {
    std::vector<float> ck(kCtx * kDim), cv(kCtx * kDim);
    if (!zen::d3d12::debug_read_kv(0, ck.data(), cv.data())) {
        std::printf("  (cache readback unavailable)\n");
        return;
    }
    for (std::size_t p = 0; p < 2; ++p) {
        std::printf("  cache[%zu] k=%g %g %g %g | v=%g %g %g %g\n", p, ck[p * 4 + 0],
                    ck[p * 4 + 1], ck[p * 4 + 2], ck[p * 4 + 3], cv[p * 4 + 0],
                    cv[p * 4 + 1], cv[p * 4 + 2], cv[p * 4 + 3]);
    }
}

int stage1() {
    if (!zen::d3d12::kv_cache_configure(2, kCtx, 1, kDim)) return 2;
    const float q[kDim] = {1.0f, 0.5f, -0.25f, 0.75f};
    const float k[kDim] = {0.5f, -1.0f, 0.25f, 0.0f};
    const float v[kDim] = {0.5f, -0.25f, 0.75f, 2.0f};
    const float cos_t[2] = {1.0f, 1.0f};
    const float sin_t[2] = {0.0f, 0.0f};
    float out[kDim]{};
    if (!zen::d3d12::attention_block(q, k, v, cos_t, sin_t, out, 1, 1, kDim, 2, 0, 0, 0, false))
        return 2;
    double worst = 0.0;
    for (std::size_t i = 0; i < kDim; ++i) worst = std::fmax(worst, std::fabs(double(out[i]) - v[i]));
    std::printf("stage1 attention only        worst=%.3e %s\n", worst,
                worst <= 1e-6 ? "PASS" : "MISMATCH");
    return worst <= 1e-6 ? 0 : 1;
}

int stage2() {
    if (!zen::d3d12::kv_cache_configure(2, kCtx, 1, kDim)) return 2;
    const float q[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float k0[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float v0[kDim] = {0.0f, 1.0f, 2.0f, 3.0f};
    const float k1[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float v1[kDim] = {1.0f, 2.0f, 3.0f, 4.0f};
    if (!zen::d3d12::kv_cache_append(0, 0, k0, v0, 1, kDim)) return 2;
    if (!zen::d3d12::kv_cache_append(0, 1, k1, v1, 1, kDim)) return 2;

    float out[kDim]{};
    const float inv = 1.0f / std::sqrt(float(kDim));
    if (!zen::d3d12::flash_attention_prefill(q, nullptr, nullptr, out, 1, 1, 1, kDim, inv, 0, 1,
                                             kCtx, 1, kDim, false)) {
        std::printf("stage2 flash_attention_prefill failed\n");
        return 2;
    }
    double worst = 0.0;
    for (std::size_t d = 0; d < kDim; ++d) {
        const double mean = 0.5 * (double(v0[d]) + double(v1[d]));
        const double err = std::fabs(double(out[d]) - mean);
        worst = std::fmax(worst, err);
        if (err > 1e-5) std::printf("  read dim %zu got %f expected %f\n", d, double(out[d]), mean);
    }
    std::printf("stage2 cache read path       worst=%.3e %s\n", worst,
                worst <= 2e-5 ? "PASS" : "MISMATCH");
    return worst <= 2e-5 ? 0 : 1;
}

int stage3() {
    if (!zen::d3d12::kv_cache_configure(2, kCtx, 1, kDim)) return 2;
    {
        const float zero[kDim] = {0, 0, 0, 0};
        for (std::size_t p = 0; p < kCtx; ++p)
            for (std::size_t l = 0; l < 2; ++l)
                if (!zen::d3d12::kv_cache_append(l, p, zero, zero, 1, kDim)) return 2;
    }
    std::printf("stage3 after zero prefill:\n");
    dump_cache();
    const float q[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float k[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float cos_t[2] = {1.0f, 1.0f};
    const float sin_t[2] = {0.0f, 0.0f};
    double worst = 0.0;
    for (std::size_t p = 0; p < 2; ++p) {
        const float v[kDim] = {float(p), float(p) + 1.0f, float(p) + 2.0f, float(p) + 3.0f};
        float out[kDim]{};
        if (!zen::d3d12::attention_block(q, k, v, cos_t, sin_t, out, 1, 1, kDim, 2, 0, p, 0,
                                        false))
            return 2;
        for (std::size_t d = 0; d < kDim; ++d) {
            double mean = 0.0;
            for (std::size_t t = 0; t <= p; ++t) mean += double(t) + double(d);
            mean /= double(p + 1);
            const double err = std::fabs(double(out[d]) - mean);
            if (err > worst) worst = err;
            if (err > 1e-5)
                std::printf("  step %zu dim %zu got %f expected %f\n", p, d, double(out[d]), mean);
        }
        dump_cache();
    }
    std::printf("stage3 attention_block write worst=%.3e %s\n", worst,
                worst <= 2e-5 ? "PASS" : "MISMATCH");
    return worst <= 2e-5 ? 0 : 1;
}

int stage4() {
    if (!zen::d3d12::kv_cache_configure(2, kCtx, 1, kDim)) return 2;
    const float q[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float k[kDim] = {1.0f, 0.0f, 0.0f, 0.0f};
    const float cos_t[2] = {1.0f, 1.0f};
    const float sin_t[2] = {0.0f, 0.0f};
    const float v0[kDim] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float v1[kDim] = {2.0f, 0.0f, 0.0f, 0.0f};
    float out[kDim]{};
    if (!zen::d3d12::attention_block(q, k, v0, cos_t, sin_t, out, 1, 1, kDim, 2, 0, 0, 0, false))
        return 2;
    if (!zen::d3d12::attention_block(q, k, v1, cos_t, sin_t, out, 1, 1, kDim, 2, 0, 1, 0, false))
        return 2;
    // Uniform softmax over two equal scores => w1 = 0.5 => out[0] = 1.0 exactly.
    std::printf("stage4 basis weight got out[0]=%f expected 1.000000, out[1]=%f expected 0\n",
                double(out[0]), double(out[1]));
    dump_cache();
    return std::fabs(double(out[0]) - 1.0) <= 2e-5 ? 0 : 1;
}

int stage5() {
    // Is the rope the attention block applies to Q the identity when cos=1, sin=0?
    const float q[kDim] = {1.0f, 0.5f, -0.25f, 0.75f};
    const float cos_t[2] = {1.0f, 1.0f};
    const float sin_t[2] = {0.0f, 0.0f};
    float out[kDim]{};
    if (!zen::d3d12::rope_apply(q, cos_t, sin_t, out, 1, kDim, 2, false)) return 2;
    double worst = 0.0;
    for (std::size_t i = 0; i < kDim; ++i) worst = std::fmax(worst, std::fabs(out[i] - q[i]));
    std::printf("stage5 rope identity 1x4     out = %g %g %g %g worst=%.3e %s\n", out[0], out[1],
                out[2], out[3], worst, worst <= 1e-7 ? "PASS" : "MISMATCH");
    return worst <= 1e-7 ? 0 : 1;
}

// stage 6: does kv_cache_append alone put the right K at pos 0?
int stage6() {
    if (!zen::d3d12::kv_cache_configure(2, kCtx, 1, kDim)) return 2;
    const float zero[kDim] = {0, 0, 0, 0};
    for (std::size_t p = 0; p < kCtx; ++p)
        if (!zen::d3d12::kv_cache_append(0, p, zero, zero, 1, kDim)) return 2;
    const float k[kDim] = {3.0f, 4.0f, 5.0f, 6.0f};
    const float v[kDim] = {7.0f, 8.0f, 9.0f, 10.0f};
    if (!zen::d3d12::kv_cache_append(0, 0, k, v, 1, kDim)) return 2;
    std::printf("stage6 after append(0,0,k=3..6):\n");
    dump_cache();
    return 0;
}

}  // namespace

int main() {
    const int a = stage1();
    const int b = stage2();
    const int c = stage3();
    const int d = stage4();
    const int e = stage5();
    const int f = stage6();
    return (a == 0 && b == 0 && c == 0 && d == 0 && e == 0 && f == 0) ? 0 : 1;
}
