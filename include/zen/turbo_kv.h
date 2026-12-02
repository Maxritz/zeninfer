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
// Layout of one row (d = one kv head's head_dim), per 32-value block:
//
//   [ f16 block scale ][ ceil(n/8) * 3 bytes of packed 3-bit codes ]   n = 32
//
// At d=256 that is 8 * 14 = 112 bytes against f16's 512 (4.6x); at d=128, 56
// against 256 (4.6x).
//
// One scale per ROW is not enough, and that is measured rather than argued. A
// single sigma assumes every coordinate of the rotated row has the same
// magnitude, and real KV rows violate that: the approximate Walsh-Hadamard
// transform spreads outliers but does not equalise them, so one wide-magnitude
// lane sets the row's sigma and every quiet lane is then rounded to a handful
// of coarse levels. In the model that reads as a cache that is fine for one
// token and then drifts: on Qwen3-30B-A3B the per-row form held 8 of 16 token
// ids and swapped one token at a 1.5-logit argmax margin. A block scale is what
// the reference implementation (Kraken-x include/krk/turbo_kv.hpp, the `rot4`
// layout) settled on after the same failure, and what the paper's KV experiment
// does when it spends 3 bits on 32 outlier channels and 2 on the other 96: put
// the precision where the magnitude is. It costs 2 bytes per 32 values, and the
// reconstruction MSE on a row with one loud lane drops by the outlier's energy
// factor.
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

// Keys are stored at 3 bits and values at 4. That is not a compromise: values
// are averaged, not dotted, so their reconstruction error is the attention
// output's error, and halving it (distortion 0.033 -> 0.0095) is what keeps a
// decode from drifting off the full-precision tokens. Keys only ever enter a
// dot product, where per-coordinate errors cancel, so they stay at 3 bits and
// pay for the value bits: 56 + 72 = 128 bytes per (layer, position) at d=128
// against f16's 512 (4x). This is also the split production TurboQuant uses
// (vLLM: key_quant_bits 3, value_quant_bits 4).
inline constexpr int kTurboBitsValue = 4;
inline constexpr int kTurboLevelsValue = 1 << kTurboBitsValue;
inline constexpr float kTurboCentroidValue[kTurboLevelsValue] = {
    -2.73258956f, -2.06901721f, -1.61804637f, -1.25623118f,
    -0.94234045f, -0.65675911f, -0.38804829f, -0.12839503f,
     0.12839503f,  0.38804829f,  0.65675911f,  0.94234045f,
     1.25623118f,  1.61804637f,  2.06901721f,  2.73258956f};
inline constexpr float kTurboBoundaryValue[kTurboLevelsValue - 1] = {
    -2.40080339f, -1.84353179f, -1.43713878f, -1.09928581f,
    -0.79954978f, -0.52240370f, -0.25822166f, 0.0f,
     0.25822166f,  0.52240370f,  0.79954978f,  1.09928581f,
     1.43713878f,  1.84353179f,  2.40080339f};

// Number of 32-value blocks in a row.
std::size_t block_count(std::size_t d) noexcept;
// Bytes of one row's codes, without the per-block scales. `bits` is 3 (keys) or
// 4 (values); every function below takes the same argument and defaults to the
// key width.
std::size_t code_bytes(std::size_t d, int bits = kTurboBits) noexcept;
// Bytes of a whole row: codes plus one f16 scale per 32-value block.
std::size_t row_bytes(std::size_t d, int bits = kTurboBits) noexcept;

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

// The scale of one stored block (0 <= block < block_count(d)).
float block_scale(const std::uint8_t* row, std::size_t d, std::size_t block,
                  int bits = kTurboBits) noexcept;

// 1 / shrinkage, where shrinkage = E[centroid(x) * x] / E[x^2] over x ~ N(0,1).
//
// An MSE-optimal quantizer is not an unbiased estimator of its input, and the
// bias is not noise: every coordinate comes back multiplied by the same
// constant. For this codebook that constant is 0.9654 at 3 bits and 0.9905 at
// 4, so without this factor every attention score is 3.5% too small -- every
// softmax is flatter than it should be -- and every weighted value sum is 3.5%
// too small, at every layer. The paper measures the same effect (at 1 bit the
// factor is 2/pi) and removes it by spending a bit on a QJL residual; the
// multiplicative part is free to remove exactly, because the codebook already
// contains it. Measured on Qwen3-30B-A3B (4-token prompt, 16 new): the
// correction moves where the runs first split, but it does not buy exact id
// parity -- one token still swaps, at a step where the quantised run's own
// top1-top2 gap is 0.02 logits. `tests/kv_quant_parity.cmake` is the contract
// that records this: the prefill token must match, a differing token must sit
// inside that near-tie, and the tails must realign across it.
float score_gain(int bits = kTurboBits) noexcept;

// Quantizes one d-element vector into `row` (row_bytes(d) long). `scratch` is
// 2*d floats: the rotated vector, then the transform's own working buffer.
void pack_row(const float* x, std::size_t d, std::uint32_t seed, std::uint8_t* row,
              float* scratch, int bits = kTurboBits) noexcept;

// Reconstructs a row into the rotated basis. This is what attention consumes:
// scores and weighted sums are both linear in the rot basis.
void unpack_row(const std::uint8_t* row, std::size_t d, float* y,
                int bits = kTurboBits) noexcept;

// <q_rot, row> for a query already rotated with the row's basis, without
// materializing the whole key. Equal to a true score up to the quantizer's own
// error.
float dot_row(const float* q_rot, const std::uint8_t* row, std::size_t d,
              int bits = kTurboBits) noexcept;

// True when the packed code for index `i` of a row is the codebook index closest
// to `value`; exposed so the parity check can test the quantizer coordinate by
// coordinate rather than only through its aggregate.
int nearest(float value, int bits = kTurboBits) noexcept;

}  // namespace zen::kv
