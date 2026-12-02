#include "zen/turbo_kv.h"

#include <cmath>
#include <cstring>

namespace zen::kv {
namespace {

constexpr std::uint64_t kSeedBase = 0x243F6A8885A308D3ull;

// One 64-bit mix (splitmix64's finaliser). The sign pattern has to be the same
// on every run and every machine, so it comes from this, not from <random>.
std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// In-place orthogonal Hadamard over the largest power-of-two chunks of `v`, each
// normalised by 1/sqrt(chunk).
//
// The transform only has to be orthogonal for <q,k> = <Hq,Hk> to hold, and a
// block-diagonal Hadamard is, for any d. Chunking therefore handles head widths
// that are not powers of two (96 = 64 + 32) at the cost of some global mixing.
// The normalisation has to be per chunk: one global 1/sqrt(d) would leave a
// chunked vector non-orthogonal and silently rescale every score.
void hadamard(float* v, std::size_t d) noexcept {
    std::size_t off = 0;
    while (off < d) {
        std::size_t len = 1;
        while (off + len * 2 <= d) len <<= 1;
        for (std::size_t h = 1; h < len; h <<= 1) {
            for (std::size_t i = 0; i < len; i += h << 1) {
                for (std::size_t j = i; j < i + h; ++j) {
                    const float a = v[off + j];
                    const float b = v[off + j + h];
                    v[off + j] = a + b;
                    v[off + j + h] = a - b;
                }
            }
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(len));
        for (std::size_t j = 0; j < len; ++j) v[off + j] *= scale;
        off += len;
    }
}

std::size_t payload_bytes(std::size_t d) noexcept {
    return (d + 7) / 8 * 3;
}

}  // namespace

std::size_t code_bytes(std::size_t d) noexcept { return payload_bytes(d); }

std::size_t row_bytes(std::size_t d) noexcept { return payload_bytes(d) + sizeof(float); }

std::uint32_t seed(std::uint32_t layer, std::uint32_t head) noexcept {
    std::uint64_t s = kSeedBase;
    s = mix(s ^ (static_cast<std::uint64_t>(layer) + 1));
    s = mix(s ^ (static_cast<std::uint64_t>(head) + 1));
    return static_cast<std::uint32_t>(s);
}

void rotate(const float* x, float* y, std::size_t d, std::uint32_t seed,
            float* scratch) noexcept {
    (void)scratch;   // the sign pass is done in place; kept for the callers' shape
    if (d == 0) return;
    std::uint64_t s = mix(static_cast<std::uint64_t>(seed));
    for (std::size_t j = 0; j < d; ++j) {
        if ((j & 63) == 0 && j != 0) s = mix(s);
        const float sign = ((s >> (j & 63)) & 1ull) ? -1.0f : 1.0f;
        y[j] = x[j] * sign;
    }
    hadamard(y, d);
}

void unrotate(const float* y, float* x, std::size_t d, std::uint32_t seed,
              float* scratch) noexcept {
    (void)scratch;
    if (d == 0) return;
    std::memcpy(x, y, d * sizeof(float));
    hadamard(x, d);
    std::uint64_t s = mix(static_cast<std::uint64_t>(seed));
    for (std::size_t j = 0; j < d; ++j) {
        if ((j & 63) == 0 && j != 0) s = mix(s);
        const float sign = ((s >> (j & 63)) & 1ull) ? -1.0f : 1.0f;
        x[j] *= sign;
    }
}

float row_scale(const std::uint8_t* row, std::size_t d) noexcept {
    float s = 0.0f;
    std::memcpy(&s, row + payload_bytes(d), sizeof(float));
    return s;
}

int nearest(float value) noexcept {
    // Eight levels are a handful of compares; a binary search over seven
    // boundaries would branch just as unpredictably and not be faster.
    int idx = 0;
    while (idx < kTurboLevels - 1 && value > kTurboBoundary[idx]) ++idx;
    return idx;
}

void pack_row(const float* x, std::size_t d, std::uint32_t seed, std::uint8_t* row,
              float* scratch) noexcept {
    if (d == 0) return;
    float* rot = scratch;
    rotate(x, rot, d, seed, scratch + d);

    // The scale is the standard deviation of a rotated coordinate: after the
    // rotation every coordinate has the same variance, so one scale per vector is
    // the whole of the codebook's normalisation.
    double n2 = 0.0;
    for (std::size_t j = 0; j < d; ++j) n2 += static_cast<double>(rot[j]) * rot[j];
    const float sigma = static_cast<float>(std::sqrt(n2 / static_cast<double>(d)));
    const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;

    const std::size_t payload = payload_bytes(d);
    std::memset(row, 0, payload);
    std::uint32_t acc = 0;
    int in_group = 0;
    std::size_t out = 0;
    for (std::size_t j = 0; j < d; ++j) {
        acc |= static_cast<std::uint32_t>(nearest(rot[j] * inv)) << (3 * in_group);
        if (++in_group == 8) {
            row[out++] = static_cast<std::uint8_t>(acc & 0xffu);
            row[out++] = static_cast<std::uint8_t>((acc >> 8) & 0xffu);
            row[out++] = static_cast<std::uint8_t>((acc >> 16) & 0xffu);
            acc = 0;
            in_group = 0;
        }
    }
    if (in_group != 0) {
        row[out++] = static_cast<std::uint8_t>(acc & 0xffu);
        row[out++] = static_cast<std::uint8_t>((acc >> 8) & 0xffu);
        row[out++] = static_cast<std::uint8_t>((acc >> 16) & 0xffu);
    }
    std::memcpy(row + payload, &sigma, sizeof(float));
}

void unpack_row(const std::uint8_t* row, std::size_t d, float* y) noexcept {
    if (d == 0) return;
    const float sigma = row_scale(row, d);
    std::size_t in = 0;
    std::size_t j = 0;
    while (j < d) {
        const std::uint32_t bits = static_cast<std::uint32_t>(row[in]) |
                                   (static_cast<std::uint32_t>(row[in + 1]) << 8) |
                                   (static_cast<std::uint32_t>(row[in + 2]) << 16);
        in += 3;
        for (int b = 0; b < 8 && j < d; ++b, ++j)
            y[j] = sigma * kTurboCentroid[(bits >> (3 * b)) & 7u];
    }
}

float dot_row(const float* q_rot, const std::uint8_t* row, std::size_t d) noexcept {
    if (d == 0) return 0.0f;
    const float sigma = row_scale(row, d);
    float acc = 0.0f;
    std::size_t in = 0;
    std::size_t j = 0;
    while (j < d) {
        const std::uint32_t bits = static_cast<std::uint32_t>(row[in]) |
                                   (static_cast<std::uint32_t>(row[in + 1]) << 8) |
                                   (static_cast<std::uint32_t>(row[in + 2]) << 16);
        in += 3;
        for (int b = 0; b < 8 && j < d; ++b, ++j)
            acc += q_rot[j] * (sigma * kTurboCentroid[(bits >> (3 * b)) & 7u]);
    }
    return acc;
}

}  // namespace zen::kv
