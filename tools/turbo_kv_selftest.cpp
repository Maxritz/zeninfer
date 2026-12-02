// Gate for the 3-bit TurboQuant KV codec (include/zen/turbo_kv.h).
//
// Three things are checked, and each one is a way the codec could be silently
// wrong rather than slow:
//
//   * the codebook. The centroids and boundaries are a copy of the 3-bit
//     Lloyd-Max solution for N(0,1). They are re-derived here by Lloyd iteration
//     over quadrature, so a wrong constant fails instead of quietly coarsening
//     every coordinate.
//   * the rotation. The basis has to be orthogonal and its inverse has to be
//     S H (not H S, and not applying the forward transform twice): both are
//     checked directly, not inferred from the reconstruction error.
//   * the distortion. The documented TurboQuant figure is 0.03 normalised MSE at
//     3 bits (arXiv:2504.19874). Measured MSE and inner-product error are
//     printed next to the byte ratio so the saving is never quoted without its
//     cost.
//
// Deterministic: the vectors come from an LCG and an Irwin-Hall sum, so the
// numbers are identical on every run and every machine.

#include "zen/turbo_kv.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

std::uint64_t g_lcg = 0x0123456789ABCDEFull;

double uniform() {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

// Irwin-Hall 12: a deterministic standard normal, pure arithmetic so two
// machines agree bit for bit.
double gaussian() {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += uniform();
    return s - 6.0;
}

double normal_pdf(double x) { return std::exp(-0.5 * x * x); }

// Simpson over [a, b] with a fixed number of subintervals.
constexpr int kIntervals = 4096;

double integrate(double a, double b, bool first_moment) {
    if (!(b > a)) return 0.0;
    const double h = (b - a) / kIntervals;
    double sum = first_moment ? (a * normal_pdf(a) + b * normal_pdf(b))
                              : (normal_pdf(a) + normal_pdf(b));
    for (int i = 1; i < kIntervals; ++i) {
        const double x = a + i * h;
        const double f = normal_pdf(x) * (first_moment ? x : 1.0);
        sum += f * ((i & 1) ? 4.0 : 2.0);
    }
    return sum * h / 3.0;
}

// Lloyd-Max for N(0,1), solved at whatever width the codebook under test has.
struct Codebook {
    double centroid[zen::kv::kTurboLevelsValue]{};
    double boundary[zen::kv::kTurboLevelsValue - 1]{};
    int levels{};
};

Codebook solve_lloyd(int levels) {
    Codebook cb;
    cb.levels = levels;
    // Uniform initialisation over the bulk of the distribution; the iteration
    // moves the levels to where the density is.
    const double lo = -2.4, hi = 2.4;
    for (int i = 0; i < levels; ++i) {
        cb.centroid[i] = lo + (hi - lo) * (i + 0.5) / levels;
        if (i + 1 < levels) cb.boundary[i] = (i + 1) * (hi - lo) / levels + lo;
    }
    constexpr double kFar = 12.0;
    for (int iteration = 0; iteration < 200; ++iteration) {
        double next[zen::kv::kTurboLevelsValue]{};
        for (int i = 0; i < levels; ++i) {
            const double a = i == 0 ? -kFar : cb.boundary[i - 1];
            const double b = i + 1 == levels ? kFar : cb.boundary[i];
            const double mass = integrate(a, b, false);
            // An empty cell would divide by zero; keep the old level instead of
            // producing a NaN that would compare equal to nothing and read as
            // "the codebook check passed".
            next[i] = mass > 1e-300 ? integrate(a, b, true) / mass : cb.centroid[i];
        }
        double moved = 0.0;
        for (int i = 0; i < levels; ++i) {
            moved = std::fmax(moved, std::fabs(next[i] - cb.centroid[i]));
            cb.centroid[i] = next[i];
        }
        for (int i = 0; i + 1 < levels; ++i)
            cb.boundary[i] = 0.5 * (cb.centroid[i] + cb.centroid[i + 1]);
        if (moved < 1e-12) break;
    }
    return cb;
}

int g_failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL %s\n", what);
    ++g_failures;
}

std::vector<float> unit_vector(std::size_t d) {
    std::vector<float> v(d);
    double n2 = 0.0;
    for (std::size_t i = 0; i < d; ++i) {
        v[i] = static_cast<float>(gaussian());
        n2 += static_cast<double>(v[i]) * v[i];
    }
    const double inv = n2 > 0.0 ? 1.0 / std::sqrt(n2) : 0.0;
    for (std::size_t i = 0; i < d; ++i) v[i] = static_cast<float>(v[i] * inv);
    return v;
}

}  // namespace

int main() {
    // 1. Both codebooks: 3 bits for keys, 4 for values.
    {
        const Codebook k3 = solve_lloyd(zen::kv::kTurboLevels);
        double max_c = 0.0, max_b = 0.0;
        for (int i = 0; i < zen::kv::kTurboLevels; ++i)
            max_c = std::fmax(max_c, std::fabs(k3.centroid[i] - zen::kv::kTurboCentroid[i]));
        for (int i = 0; i + 1 < zen::kv::kTurboLevels; ++i)
            max_b = std::fmax(max_b, std::fabs(k3.boundary[i] - zen::kv::kTurboBoundary[i]));
        std::printf("codebook 3-bit: max |centroid - solved| = %.3e, max |boundary - solved| = %.3e\n",
                    max_c, max_b);
        check(max_c <= 1e-4, "stored 3-bit centroids do not match the solved codebook");
        check(max_b <= 1e-4, "stored 3-bit boundaries do not match the solved codebook");

        const Codebook k4 = solve_lloyd(zen::kv::kTurboLevelsValue);
        double v_c = 0.0, v_b = 0.0;
        for (int i = 0; i < zen::kv::kTurboLevelsValue; ++i)
            v_c = std::fmax(v_c, std::fabs(k4.centroid[i] - zen::kv::kTurboCentroidValue[i]));
        for (int i = 0; i + 1 < zen::kv::kTurboLevelsValue; ++i)
            v_b = std::fmax(v_b, std::fabs(k4.boundary[i] - zen::kv::kTurboBoundaryValue[i]));
        std::printf("codebook 4-bit: max |centroid - solved| = %.3e, max |boundary - solved| = %.3e\n",
                    v_c, v_b);
        check(v_c <= 1e-4, "stored 4-bit centroids do not match the solved codebook");
        check(v_b <= 1e-4, "stored 4-bit boundaries do not match the solved codebook");
    }

    // 2. The row layout, against the documented sizes.
    std::printf("row bytes (key 3-bit / value 4-bit): d=128 -> %zu / %zu (f16 256), "
                "d=256 -> %zu / %zu (f16 512), d=96 -> %zu / %zu, d=100 -> %zu / %zu\n",
                zen::kv::row_bytes(128), zen::kv::row_bytes(128, 4),
                zen::kv::row_bytes(256), zen::kv::row_bytes(256, 4),
                zen::kv::row_bytes(96), zen::kv::row_bytes(96, 4),
                zen::kv::row_bytes(100), zen::kv::row_bytes(100, 4));
    // 8 blocks x (2-byte f16 scale + 12 code bytes) = 112 at d=256, and 4 x 14 =
    // 56 at d=128: 4.6x against f16's 512/256.
    check(zen::kv::row_bytes(256) == 112, "d=256 row is not 112 bytes");
    check(zen::kv::row_bytes(128) == 56, "d=128 row is not 56 bytes");
    check(zen::kv::block_count(128) == 4 && zen::kv::block_count(96) == 3,
          "block count is not ceil(d/32)");
    // A width that is not a multiple of 32 still rounds each block's payload up
    // to whole bytes rather than dropping the tail: d=100 is 32+32+32+4, and the
    // 4-value tail is 12 bits, i.e. 2 bytes.
    check(zen::kv::code_bytes(100) == 38, "d=100 payload is not 38 bytes");
    check(zen::kv::row_bytes(100) == 46, "d=100 row is not 46 bytes");

    // Different (layer, kv head) pairs must not share a basis, or the signs of
    // one head's keys would alias another's.
    check(zen::kv::seed(0, 0) != zen::kv::seed(0, 1), "seeds do not vary with the kv head");
    check(zen::kv::seed(1, 0) != zen::kv::seed(0, 0), "seeds do not vary with the layer");

    // 3. The rotation, per width including a non-power-of-two and a
    // non-multiple-of-8 one.
    for (std::size_t d : {std::size_t(96), std::size_t(128), std::size_t(256),
                          std::size_t(576)}) {
        const std::size_t samples = 64;
        std::vector<float> q = unit_vector(d);
        std::vector<float> k = unit_vector(d);
        std::vector<float> scratch(2 * d);
        std::vector<float> qr(d), kr(d), back(d);

        const std::uint32_t s = zen::kv::seed(3, 1);
        zen::kv::rotate(q.data(), qr.data(), d, s, scratch.data());
        zen::kv::rotate(k.data(), kr.data(), d, s, scratch.data());

        double dot_plain = 0.0, dot_rotated = 0.0;
        for (std::size_t i = 0; i < d; ++i) {
            dot_plain += static_cast<double>(q[i]) * k[i];
            dot_rotated += static_cast<double>(qr[i]) * kr[i];
        }
        check(std::fabs(dot_plain - dot_rotated) <= 1e-5,
              "the rotation does not preserve inner products");

        // The inverse is S H, not H S and not the forward transform again.
        zen::kv::unrotate(qr.data(), back.data(), d, s, scratch.data());
        double max_diff = 0.0;
        for (std::size_t i = 0; i < d; ++i)
            max_diff = std::fmax(max_diff, std::fabs(static_cast<double>(back[i]) - q[i]));
        check(max_diff <= 1e-5, "unrotate is not the exact inverse of rotate");

        // Distortion and inner-product error over independent samples.
        double mse_sum = 0.0, dot_err_sum = 0.0, dot_err_max = 0.0;
        // Sized for the wider of the two layouts below: the value rows are 4-bit
        // and pack_row writes row_bytes(d, 4) bytes, not row_bytes(d).
        std::vector<std::uint8_t> row(zen::kv::row_bytes(d, 4));
        std::vector<float> key, rebuilt(d + 8), qs;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            key = unit_vector(d);
            qs = unit_vector(d);
            zen::kv::pack_row(key.data(), d, s, row.data(), scratch.data());
            zen::kv::unpack_row(row.data(), d, rebuilt.data());
            // unpack_row returns the ROTATED basis, which is what attention
            // consumes; the reconstruction only compares with the original key
            // after the row's own inverse. Comparing the rotated vector with the
            // unrotated key measures the rotation, not the quantizer.
            zen::kv::unrotate(rebuilt.data(), back.data(), d, s, scratch.data());
            double err = 0.0;
            for (std::size_t i = 0; i < d; ++i) {
                const double e = static_cast<double>(back[i]) - key[i];
                err += e * e;
            }
            mse_sum += err;

            std::vector<float> q_rot(d);
            zen::kv::rotate(qs.data(), q_rot.data(), d, s, scratch.data());
            double truth = 0.0;
            for (std::size_t i = 0; i < d; ++i)
                truth += static_cast<double>(qs[i]) * key[i];
            const double got = zen::kv::dot_row(q_rot.data(), row.data(), d);
            const double e = std::fabs(got - truth);
            dot_err_sum += e;
            dot_err_max = std::fmax(dot_err_max, e);
        }
        // The value width, on the same vectors: this is the number that decides
        // whether a decode keeps the full-precision tokens, because attention
        // output is a weighted average of these reconstructions.
        double mse_v_sum = 0.0;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            key = unit_vector(d);
            zen::kv::pack_row(key.data(), d, s, row.data(), scratch.data(), 4);
            zen::kv::unpack_row(row.data(), d, rebuilt.data(), 4);
            zen::kv::unrotate(rebuilt.data(), back.data(), d, s, scratch.data());
            double err = 0.0;
            for (std::size_t i = 0; i < d; ++i) {
                const double e = static_cast<double>(back[i]) - key[i];
                err += e * e;
            }
            mse_v_sum += err;
        }
        const double mse = mse_sum / samples;
        const double mse_v = mse_v_sum / samples;
        std::printf("d=%-4zu mse_3=%.4f mse_4=%.4f  dot_err mean=%.4f max=%.4f  "
                    "bytes=%zu+%zu (f16 %zu, %.2fx)\n",
                    d, mse, mse_v, dot_err_sum / samples, dot_err_max,
                    zen::kv::row_bytes(d), zen::kv::row_bytes(d, 4), 2 * d,
                    double(2 * d) / double(zen::kv::row_bytes(d) + zen::kv::row_bytes(d, 4)));
        // The documented distortion is 0.03 at 3 bits; 0.05 leaves room for the
        // Walsh-Hadamard basis standing in for the dense one.
        check(mse <= 0.05, "normalised reconstruction MSE exceeds the 3-bit bound");
        // 4-bit distortion is 0.0095 by the paper's own table; 0.015 leaves the
        // same headroom the 3-bit bound has.
        check(mse_v <= 0.015, "normalised value MSE exceeds the 4-bit bound");
        // A codebook that silently coarsened would show up here as an error the
        // size of a unit vector. These are still biased (the MSE-optimal form is
        // not unbiased for inner products), which is why the bound is loose
        // rather than exact.
        check(dot_err_max <= 0.20, "inner-product error is too large to be the 3-bit codec");
    }

    if (g_failures != 0) {
        std::printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: codebook, rotation and distortion within the documented bounds\n");
    return 0;
}
