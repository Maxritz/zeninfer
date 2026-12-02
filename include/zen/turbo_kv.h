#pragma once
// 3-bit TurboQuant KV rows, in a Hadamard-rotated basis.
//
// Why this exists
// ---------------
// A KV row is a head_dim vector. Stored as f32 it costs 4 bytes per element, and
// with `layers` rows per position that is the dominant per-token memory of a long
// decode: 1.6 GB at 8192 positions on a 48-layer, 4-kv-head, 128-dim model.
//
// TurboQuant (Zandieh et al., "TurboQuant: Online Vector Quantization with
// Near-optimal Distortion Rate", arXiv:2504.19874) does three things per vector:
//
//   1. multiply by a random rotation, so every coordinate has the same
//      distribution (Beta(d/2, d/2), converging to N(0, 1/d) as d grows) and no
//      single lane dominates the error;
//   2. quantize each coordinate independently with the Lloyd-Max codebook for
//      that distribution (the MSE-optimal scalar quantizer at b bits);
//   3. store one scale per vector, because keys are not unit vectors.
//
// At 3 bits the paper's distortion is 0.03 against a Shannon bound of 0.0156.
//
// The form here is the MSE-optimal one. The paper's inner-product variant spends
// one of the three bits on a QJL residual sketch so that E[<y, x_hat>] = <y, x>
// exactly; that is deliberately not here, this is the first step.
//
// The rotation is not a dense Haar-random matrix.
//
// A dense Pi costs d^2 floats per head (256 KiB at d=256) and O(d^2) per vector,
// which no KV path can pay. Instead it is a randomized fast Walsh-Hadamard
// transform: random +-1 signs, then H/sqrt(chunk). H is orthogonal, so inner
// products are preserved exactly (<q,k> = <Hq,Hk>), its entries are
// +-1/sqrt(d), which is the sub-Gaussian concentration argument the codebook
// needs, and it costs O(d log d) with no storage. QuaRot and SpinQuant make the
// same substitution for the same reason.
//
// The rotation is seeded per (layer, kv head), not per vector.
//
// Every key of one head shares it, so a query rotates once and the cache stores
// only the rotated coefficients. H is symmetric and orthogonal, so the keys never
// have to be rotated back: the score is <Hq, Hk> and a value's weighted sum can
// be accumulated in the rotated basis and rotated once per output.
//
// Layout of one row (d = one kv head's head_dim):
//
//   [ ceil(d/8) * 3 bytes of packed 3-bit codes ][ f32 scale ]
//
// At d=256 that is 100 bytes against f16's 512 (5.1x); at d=128, 52 against 256
// (4.9x).
//
// Determinism: the sign pattern comes from a fixed mix of the (layer, head)
// seed, so two runs, two threads and two machines derive the same basis. A basis
// that differed between runs would make a cached row unreadable across a restart
// and would turn the parity tests flaky instead of red.
//
// Threading: every function here is pure over its arguments, allocates nothing
// and shares no state, so it can run on any thread. `rotate`/`pack_row` take
// scratch because they must not allocate in a decode loop.

#include <cstddef>
#include <cstdint>

namespace zen::kv {

// Bits per coordinate, and the Lloyd-Max codebook for N(0,1) at that width. The
// centroids and boundaries are the textbook 3-bit values for the unit normal;
// tests/turbo_kv_parity.cmake re-derives them by Lloyd iteration and fails when
// the table and the solved codebook disagree, so the copy is checked rather than
// trusted.
inline constexpr int kTurboBits = 3;
inline constexpr int kTurboLevels = 1 << kTurboBits;
inline constexpr float kTurboCentroid[kTurboLevels] = {
    -2.15194566f, -1.34390926f, -0.75600525f, -0.24509420f,
     0.24509420f,  0.75600525f,  1.34390926f,  2.15194566f};
inline constexpr float kTurboBoundary[kTurboLevels - 1] = {
    -1.74793313f, -1.05003882f, -0.50062380f, 0.0f,
     0.50062380f,  1.05003882f,  1.74793313f};

// Bytes of one row's payload (without the f32 scale).
std::size_t code_bytes(std::size_t d) noexcept;
// Bytes of a whole row, payload plus the f32 scale.
std::size_t row_bytes(std::size_t d) noexcept;

// The basis for one (layer, kv head). Equal inputs give equal seeds on every
// run and every machine.
std::uint32_t seed(std::uint32_t layer, std::uint32_t head) noexcept;

// y = H S x, the basis the keys are stored in. `scratch` is d floats.
void rotate(const float* x, float* y, std::size_t d, std::uint32_t seed,
            float* scratch) noexcept;
// x = S H y, its exact inverse. `scratch` is d floats. This is not the same
// operation as rotate (H and S do not commute), and applying rotate twice is not
// the identity.
void unrotate(const float* y, float* x, std::size_t d, std::uint32_t seed,
              float* scratch) noexcept;

// The per-vector scale of a stored row.
float row_scale(const std::uint8_t* row, std::size_t d) noexcept;

// Quantizes one d-element vector into `row` (row_bytes(d) long). `scratch` is
// 2*d floats: the rotated vector, then the sign-mixed scratch the transform
// builds on.
void pack_row(const float* x, std::size_t d, std::uint32_t seed, std::uint8_t* row,
              float* scratch) noexcept;

// Reconstructs a row into the rotated basis. This is what attention consumes:
// scores and weighted sums are both linear in the rot basis.
void unpack_row(const std::uint8_t* row, std::size_t d, float* y) noexcept;

// <q_rot, row> for a query already rotated with the row's basis, without
// materializing the whole key. Equal to a true score up to the quantizer's own
// error.
float dot_row(const float* q_rot, const std::uint8_t* row, std::size_t d) noexcept;

// True when the packed code for index `i` of a row is the codebook index closest
// to `value`; exposed so the parity check can test the quantizer coordinate by
// coordinate rather than only through its aggregate.
int nearest(float value) noexcept;

}  // namespace zen::kv
