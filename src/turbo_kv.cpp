#include "zen/turbo_kv.h"
#include "zen/quant.h"

#include <algorithm>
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

// 32 values per block: the unit the scale is shared by. A power of two so the
// block index is a shift, and wide enough that a block scale costs 2 bytes per
// 32 values (6% of the 3-bit payload) rather than 2 per 16.
constexpr std::size_t kBlock = 32;

// Code bytes of a block holding `n` values at `bits` per value (the last block
// of a width that is not a multiple of 32).
std::size_t block_code_bytes(std::size_t n, int bits) noexcept {
    return (n * std::size_t(bits) + 7) / 8;
}

const float* centroid_table(int bits) noexcept {
    return bits == kTurboBitsValue ? kTurboCentroidValue : kTurboCentroid;
}

const float* boundary_table(int bits) noexcept {
    return bits == kTurboBitsValue ? kTurboBoundaryValue : kTurboBoundary;
}

int level_count(int bits) noexcept { return 1 << bits; }

// Standard normal density, only ever evaluated at the codebook's boundaries.
double normal_pdf(double x) noexcept { return std::exp(-0.5 * x * x) * 0.3989422804014327; }

// E[centroid(x) * x] for x ~ N(0, 1), which is the factor every reconstructed
// coordinate is multiplied by. Each cell contributes centroid_k times the
// cell's first moment, and the first moment of a normal over [a, b] is
// pdf(a) - pdf(b).
double shrinkage(int bits) noexcept {
    const float* c = centroid_table(bits);
    const float* b = boundary_table(bits);
    const int levels = level_count(bits);
    double mass = 0.0;
    for (int i = 0; i < levels; ++i) {
        // The outer cells are open-ended and the normal's density vanishes at
        // +-infinity, so only the finite boundary contributes a moment there.
        const double m_lo = i == 0 ? 0.0 : normal_pdf(static_cast<double>(b[i - 1]));
        const double m_hi = i + 1 == levels ? 0.0 : normal_pdf(static_cast<double>(b[i]));
        mass += static_cast<double>(c[i]) * (m_lo - m_hi);
    }
    return mass;
}

std::uint16_t to_f16(float v) noexcept {
    std::uint16_t h = 0;
    zen::quant::encode_fp16(&v, &h, 1);
    return h;
}

float from_f16(std::uint16_t h) noexcept {
    float v = 0.0f;
    zen::quant::decode_fp16(&h, &v, 1);
    return v;
}

}  // namespace

float score_gain(int bits) noexcept {
    const double rho = shrinkage(bits);
    return rho > 0.0 ? static_cast<float>(1.0 / rho) : 1.0f;
}

std::size_t block_count(std::size_t d) noexcept { return (d + kBlock - 1) / kBlock; }

std::size_t code_bytes(std::size_t d, int bits) noexcept {
    std::size_t total = 0;
    for (std::size_t o = 0; o < d; o += kBlock)
        total += block_code_bytes(std::min(kBlock, d - o), bits);
    return total;
}

std::size_t row_bytes(std::size_t d, int bits) noexcept {
    std::size_t total = 0;
    for (std::size_t o = 0; o < d; o += kBlock)
        total += sizeof(std::uint16_t) + block_code_bytes(std::min(kBlock, d - o), bits);
    return total;
}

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

float block_scale(const std::uint8_t* row, std::size_t d, std::size_t block,
                  int bits) noexcept {
    std::size_t off = 0;
    for (std::size_t b = 0; b < block && off < row_bytes(d, bits); ++b) {
        const std::size_t o = b * kBlock;
        if (o >= d) break;
        off += sizeof(std::uint16_t) + block_code_bytes(std::min(kBlock, d - o), bits);
    }
    std::uint16_t h = 0;
    std::memcpy(&h, row + off, sizeof(h));
    return from_f16(h);
}

int nearest(float value, int bits) noexcept {
    // Eight or sixteen levels are a handful of compares; a binary search would
    // branch just as unpredictably and not be faster.
    const float* boundary = boundary_table(bits);
    const int levels = level_count(bits);
    int idx = 0;
    while (idx < levels - 1 && value > boundary[idx]) ++idx;
    return idx;
}

void pack_row(const float* x, std::size_t d, std::uint32_t seed, std::uint8_t* row,
              float* scratch, int bits) noexcept {
    if (d == 0) return;
    float* rot = scratch;
    rotate(x, rot, d, seed, scratch + d);

    // One scale per block, and it is the block's coordinate standard deviation:
    // the codebook is Lloyd-Max for N(0, 1), so sigma is exactly the scale it
    // expects. (A max-derived scale would be inflated by E[max|N|]/sigma ~ 2.35
    // and coarsen every level in the block.)
    std::size_t out = 0;
    for (std::size_t o = 0; o < d; o += kBlock) {
        const std::size_t n = std::min(kBlock, d - o);
        double m2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) m2 += static_cast<double>(rot[o + i]) * rot[o + i];
        const float sigma = static_cast<float>(std::sqrt(m2 / static_cast<double>(n)));
        const float inv = sigma > 0.0f ? 1.0f / sigma : 0.0f;
        const std::uint16_t sh = to_f16(sigma);
        std::memcpy(row + out, &sh, sizeof(sh));
        out += sizeof(sh);
        // Little-endian bit stream: code i of the block starts at bit i*bits,
        // which is what unpack_row and dot_row read back.
        std::uint32_t acc = 0;
        int acc_bits = 0;
        for (std::size_t i = 0; i < n; ++i) {
            acc |= static_cast<std::uint32_t>(nearest(rot[o + i] * inv, bits)) << acc_bits;
            acc_bits += bits;
            while (acc_bits >= 8) {
                row[out++] = static_cast<std::uint8_t>(acc & 0xffu);
                acc >>= 8;
                acc_bits -= 8;
            }
        }
        if (acc_bits) row[out++] = static_cast<std::uint8_t>(acc & 0xffu);
    }
}

void unpack_row(const std::uint8_t* row, std::size_t d, float* y, int bits) noexcept {
    if (d == 0) return;
    const float* centroid = centroid_table(bits);
    const std::uint32_t mask = std::uint32_t(level_count(bits)) - 1u;
    std::size_t in = 0;
    for (std::size_t o = 0; o < d; o += kBlock) {
        const std::size_t n = std::min(kBlock, d - o);
        std::uint16_t h = 0;
        std::memcpy(&h, row + in, sizeof(h));
        in += sizeof(h);
        const float sigma = from_f16(h);
        std::uint32_t acc = 0;
        int acc_bits = 0;
        std::size_t next = in;
        for (std::size_t i = 0; i < n; ++i) {
            while (acc_bits < bits) {
                acc |= static_cast<std::uint32_t>(row[next++]) << acc_bits;
                acc_bits += 8;
            }
            y[o + i] = sigma * centroid[acc & mask];
            acc >>= bits;
            acc_bits -= bits;
        }
        in += block_code_bytes(n, bits);
    }
}

float dot_row(const float* q_rot, const std::uint8_t* row, std::size_t d,
              int bits) noexcept {
    if (d == 0) return 0.0f;
    const float* centroid = centroid_table(bits);
    const std::uint32_t mask = std::uint32_t(level_count(bits)) - 1u;
    float acc = 0.0f;
    std::size_t in = 0;
    for (std::size_t o = 0; o < d; o += kBlock) {
        const std::size_t n = std::min(kBlock, d - o);
        std::uint16_t h = 0;
        std::memcpy(&h, row + in, sizeof(h));
        in += sizeof(h);
        const float sigma = from_f16(h);
        std::uint32_t stream = 0;
        int acc_bits = 0;
        std::size_t next = in;
        for (std::size_t i = 0; i < n; ++i) {
            while (acc_bits < bits) {
                stream |= static_cast<std::uint32_t>(row[next++]) << acc_bits;
                acc_bits += 8;
            }
            acc += q_rot[o + i] * (sigma * centroid[stream & mask]);
            stream >>= bits;
            acc_bits -= bits;
        }
        in += block_code_bytes(n, bits);
    }
    return acc;
}

}  // namespace zen::kv
