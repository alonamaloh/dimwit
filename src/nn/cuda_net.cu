// Activations are half precision, laid out [batch][point][channel], and stored
// before their ReLU: every reader applies the ReLU itself. A convolution is one
// im2col kernel, one kernel that seeds the output with bias (+ skip connection),
// and one cuBLAS matrix multiply that accumulates into it.
#include "nn/cuda_net.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nn/features.h"

namespace nn {
namespace {

constexpr int kBaseFeatures = 21;
constexpr int kLadderFeatures = kBaseFeatures + go::kLadderCodes;  // One-hot ladder codes 1..5.
constexpr int kWinExtras = 4;
constexpr int kThreads = 256;
constexpr float kRmsEps = 1e-6f;
constexpr int kChainSummaries = 5;  // Per channel: stone sum, mean, max; liberty sum, max.
constexpr size_t kBlasWorkspaceBytes = 32u << 20;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
  }
}

void check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error in ") + what + ": status " +
                             std::to_string(static_cast<int>(s)));
  }
}

unsigned blocks_for(size_t total) { return static_cast<unsigned>((total + kThreads - 1) / kThreads); }

__device__ inline size_t thread_index() {
  return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ inline float relu(float v) { return v > 0.0f ? v : 0.0f; }

// Row kernels run one warp per row of channels, so neighboring lanes read neighboring values.
constexpr int kWarp = 32;
unsigned warp_blocks_for(size_t rows) { return blocks_for(rows * kWarp); }

__device__ inline float warp_sum(float v) {
  for (int offset = kWarp / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

// 1 / rms of row x[0 .. channels), computed by the whole warp.
__device__ inline float warp_inverse_rms(const __half* x, int channels, int lane, float eps) {
  float total = 0.0f;
  for (int c = lane; c < channels; c += kWarp) {
    const float v = __half2float(x[c]);
    total += v * v;
  }
  return 1.0f / sqrtf(warp_sum(total) / channels + eps);
}

// raw: [batch][kRawPlanes][area] -> feat: [batch][area][features], with features kBaseFeatures,
// or kLadderFeatures to add the ladder codes.
__global__ void encode_kernel(const short* raw, __half* feat, int batch, int area, int features) {
  const size_t i = thread_index();
  if (i >= static_cast<size_t>(batch) * area) return;
  const int p = static_cast<int>(i % area);
  const short* r = raw + (i / area) * kRawPlanes * area;
  const int stone = r[p], libs = r[area + p], size = r[2 * area + p], ko = r[3 * area + p];
  __half* f = feat + i * features;
  for (int j = 0; j < features; ++j) f[j] = __float2half(0.0f);
  if (features == kLadderFeatures) {
    const int code = r[4 * area + p];
    if (code >= 1 && code <= go::kLadderCodes) f[kBaseFeatures - 1 + code] = __float2half(1.0f);
  }
  f[0] = __float2half(1.0f);
  f[1] = __float2half(stone == 1 ? 1.0f : 0.0f);
  f[2] = __float2half(stone == 2 ? 1.0f : 0.0f);
  if (libs > 0) {  // One-hot 1..7 and 8+, then sqrt(count)/8.
    f[2 + (libs < 8 ? libs : 8)] = __float2half(1.0f);
    f[11] = __float2half(sqrtf(static_cast<float>(libs)) / 8.0f);
  }
  if (size > 0) {  // One-hot 1..6 and 7+, then sqrt(count)/8.
    f[11 + (size < 7 ? size : 7)] = __float2half(1.0f);
    f[19] = __float2half(sqrtf(static_cast<float>(size)) / 8.0f);
  }
  f[20] = __float2half(static_cast<float>(ko));
}

// in: [batch][n*n][cin] -> cols: [batch*n*n][k*k][cin], with ReLU, zero off-board.
__global__ void im2col_kernel(const __half* in, __half* cols, int batch, int n, int cin, int k) {
  const size_t idx = thread_index();
  const int area = n * n, taps = k * k;
  if (idx >= static_cast<size_t>(batch) * area * taps * cin) return;
  const int c = static_cast<int>(idx % cin);
  const size_t rest = idx / cin;
  const int tap = static_cast<int>(rest % taps);
  const size_t row = rest / taps;
  const int p = static_cast<int>(row % area);
  const int y = p / n + tap / k - k / 2, x = p % n + tap % k - k / 2;
  float v = 0.0f;
  if (x >= 0 && y >= 0 && x < n && y < n) {
    v = relu(__half2float(in[(row - p + y * n + x) * cin + c]));
  }
  cols[idx] = __float2half(v);
}

// out[b][p][c] = bias[c] + relu(skip[b][p][c]) + per_batch[b][c]; skip and per_batch optional.
__global__ void seed_output_kernel(__half* out, const float* bias, const __half* skip,
                                   const float* per_batch, int batch, int area, int channels) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * area * channels) return;
  const int c = static_cast<int>(idx % channels);
  float v = bias[c];
  if (skip) v += relu(__half2float(skip[idx]));
  if (per_batch) v += per_batch[idx / (static_cast<size_t>(area) * channels) * channels + c];
  out[idx] = __float2half(v);
}

// act[b][p][c] += per_batch[b][c]
__global__ void add_per_batch_kernel(__half* act, const float* per_batch, int batch, int area,
                                     int channels) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * area * channels) return;
  const size_t b = idx / (static_cast<size_t>(area) * channels);
  act[idx] = __float2half(__half2float(act[idx]) + per_batch[b * channels + idx % channels]);
}

// Pools ReLU of channels [first, first+count) into out[b] = [mean | mean*s | max].
__global__ void pool_kernel(const __half* in, float* out, int batch, int area, int channels,
                            int first, int count, float s) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * count) return;
  const size_t b = idx / count;
  const int j = static_cast<int>(idx % count);
  const __half* src = in + b * area * channels + first + j;
  float sum = 0.0f, mx = 0.0f;
  for (int p = 0; p < area; ++p) {
    const float v = relu(__half2float(src[static_cast<size_t>(p) * channels]));
    sum += v;
    mx = v > mx ? v : mx;
  }
  const float mean = sum / area;
  float* o = out + b * 3 * count;
  o[j] = mean;
  o[count + j] = mean * s;
  o[2 * count + j] = mx;
}

// out[b][o] = bias[o] + sum_i w[o][i] * in[b][i]; bias optional.
__global__ void linear_kernel(const float* in, const float* w, const float* bias, float* out,
                              int batch, int nin, int nout) {
  const size_t idx = thread_index() / kWarp;  // A warp per output.
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (idx >= static_cast<size_t>(batch) * nout) return;
  const int o = static_cast<int>(idx % nout);
  const float* x = in + idx / nout * nin;
  const float* wr = w + static_cast<size_t>(o) * nin;
  float acc = 0.0f;
  for (int i = lane; i < nin; i += kWarp) acc += wr[i] * x[i];
  acc = warp_sum(acc);
  if (lane == 0) out[idx] = acc + (bias ? bias[o] : 0.0f);
}

// head: [batch][area][channels] with policy channels first. pg: [batch][cp+1], whose
// last entry is the pass logit. out: [batch][area+1].
__global__ void policy_kernel(const __half* head, const float* pg, const float* w, float bias,
                              float* out, int batch, int area, int channels, int cp) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * (area + 1)) return;
  const size_t b = idx / (area + 1);
  const int p = static_cast<int>(idx % (area + 1));
  const float* g = pg + b * (cp + 1);
  if (p == area) {
    out[idx] = g[cp];
    return;
  }
  const __half* h = head + (b * area + p) * channels;
  float acc = bias;
  for (int c = 0; c < cp; ++c) acc += w[c] * relu(__half2float(h[c]) + g[c]);
  out[idx] = acc;
}

// out[b][p] = bias + sum_c w[c] * relu(head[b][p][first + c])
__global__ void ownership_kernel(const __half* head, const float* w, float bias, float* out,
                                 int batch, int area, int channels, int first, int count) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * area) return;
  const __half* h = head + idx * channels + first;
  float acc = bias;
  for (int c = 0; c < count; ++c) acc += w[c] * relu(__half2float(h[c]));
  out[idx] = acc;
}

// score[b] = sum_p tanh(ownership[b][p])
__global__ void score_kernel(const float* ownership, float* score, int batch, int area) {
  const size_t b = thread_index();
  if (b >= static_cast<size_t>(batch)) return;
  const float* o = ownership + b * area;
  float sum = 0.0f;
  for (int p = 0; p < area; ++p) sum += tanhf(o[p]);
  score[b] = sum;
}

// features[b] = [mean of relu(z) / 6 | max of relu(z) / 6 | extras]
__global__ void win_pool_kernel(const __half* z, float* features, int batch, int area, int channels,
                                int inputs) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * channels) return;
  const size_t b = idx / channels;
  const int c = static_cast<int>(idx % channels);
  const __half* src = z + b * area * channels + c;
  float sum = 0.0f, mx = 0.0f;
  for (int p = 0; p < area; ++p) {
    const float v = relu(__half2float(src[static_cast<size_t>(p) * channels]));
    sum += v;
    mx = v > mx ? v : mx;
  }
  float* f = features + b * inputs;
  f[c] = sum / area / 6.0f;
  f[channels + c] = mx / 6.0f;
}

// The last four features: (score - komi) / area, komi / area, occupied fraction, size term.
__global__ void win_extra_kernel(const short* raw, const float* score, const float* komi,
                                 float* features, int batch, int area, int channels, int inputs,
                                 float size_term) {
  const size_t b = thread_index();
  if (b >= static_cast<size_t>(batch)) return;
  const short* stones = raw + b * kRawPlanes * area;
  int occupied = 0;
  for (int p = 0; p < area; ++p) occupied += stones[p] != 0;
  float* f = features + b * inputs + 2 * channels;
  f[0] = (score[b] - komi[b]) / area;
  f[1] = komi[b] / area;
  f[2] = static_cast<float>(occupied) / area;
  f[3] = size_term;
}

// win[b] = tanh(logit / 2), with logit = bias + sum_j w[j] * relu(hidden[b][j])
__global__ void win_out_kernel(const float* hidden, const float* w, float bias, float* win,
                               int batch, int count) {
  const size_t b = thread_index();
  if (b >= static_cast<size_t>(batch)) return;
  const float* h = hidden + b * count;
  float logit = bias;
  for (int j = 0; j < count; ++j) logit += w[j] * relu(h[j]);
  win[b] = tanhf(0.5f * logit);
}

// Kernels for the version 2 network. Its activations can be negative, so these apply no
// implicit ReLU.

__device__ inline float silu(float v) { return v / (1.0f + expf(-v)); }

// out[b][p][j] = in[b][p][j] * w[j] / rms(in[b][p]) for j < out_channels, optionally with SiLU.
__global__ void rms_kernel(const __half* in, const float* w, __half* out, int batch, int area,
                           int channels, int out_channels, bool apply_silu) {
  const size_t i = thread_index() / kWarp;
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (i >= static_cast<size_t>(batch) * area) return;
  const __half* x = in + i * channels;
  const float scale = warp_inverse_rms(x, channels, lane, kRmsEps);
  __half* o = out + i * out_channels;
  for (int j = lane; j < out_channels; j += kWarp) {
    const float v = __half2float(x[j]) * scale * w[j];
    o[j] = __float2half(apply_silu ? silu(v) : v);
  }
}

// in: [batch][n*n][cin] -> cols: [batch*n*n][k*k][cin], zero off-board.
__global__ void im2col_raw_kernel(const __half* in, __half* cols, int batch, int n, int cin, int k) {
  const size_t idx = thread_index();
  const int area = n * n, taps = k * k;
  if (idx >= static_cast<size_t>(batch) * area * taps * cin) return;
  const int c = static_cast<int>(idx % cin);
  const size_t rest = idx / cin;
  const int tap = static_cast<int>(rest % taps);
  const size_t row = rest / taps;
  const int p = static_cast<int>(row % area);
  const int y = p / n + tap / k - k / 2, x = p % n + tap % k - k / 2;
  cols[idx] = (x >= 0 && y >= 0 && x < n && y < n) ? in[(row - p + y * n + x) * cin + c]
                                                   : __float2half(0.0f);
}

// The same with 8 channels per thread, for cin a multiple of 8.
__global__ void im2col_raw8_kernel(const __half* in, __half* cols, int batch, int n, int cin, int k) {
  const size_t idx = thread_index();
  const int area = n * n, taps = k * k, groups = cin / 8;
  if (idx >= static_cast<size_t>(batch) * area * taps * groups) return;
  const int g = static_cast<int>(idx % groups);
  const size_t rest = idx / groups;
  const int tap = static_cast<int>(rest % taps);
  const size_t row = rest / taps;
  const int p = static_cast<int>(row % area);
  const int y = p / n + tap / k - k / 2, x = p % n + tap % k - k / 2;
  uint4 v = make_uint4(0, 0, 0, 0);
  if (x >= 0 && y >= 0 && x < n && y < n) {
    v = reinterpret_cast<const uint4*>(in + (row - p + y * n + x) * cin)[g];
  }
  reinterpret_cast<uint4*>(cols)[idx] = v;
}

// x[b][p][c] += bias[c]
__global__ void add_bias_kernel(__half* x, const float* bias, int batch, int area, int channels) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * area * channels) return;
  x[idx] = __float2half(__half2float(x[idx]) + bias[idx % channels]);
}

// out[b][p][j] = silu(gate[b][p][j]) * gate[b][p][hidden + j]
__global__ void swiglu_kernel(const __half* gate, __half* out, int batch, int area, int hidden) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * area * hidden) return;
  const int j = static_cast<int>(idx % hidden);
  const __half* g = gate + idx / hidden * 2 * hidden;
  out[idx] = __float2half(silu(__half2float(g[j])) * __half2float(g[hidden + j]));
}

// out[b] = [mean | mean*s | max] of in[b][.][j], for in laid out [batch][area][count].
__global__ void pool_raw_kernel(const __half* in, float* out, int batch, int area, int count, float s) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * count) return;
  const size_t b = idx / count;
  const int j = static_cast<int>(idx % count);
  const __half* src = in + b * area * count + j;
  float sum = 0.0f, mx = __half2float(src[0]);
  for (int p = 0; p < area; ++p) {
    const float v = __half2float(src[static_cast<size_t>(p) * count]);
    sum += v;
    mx = v > mx ? v : mx;
  }
  const float mean = sum / area;
  float* o = out + b * 3 * count;
  o[j] = mean;
  o[count + j] = mean * s;
  o[2 * count + j] = mx;
}

// inputs[b] = [pooled[b] | score[b] / area], the final-margin head's input.
__global__ void margin_inputs_kernel(const float* pooled, const float* score, float* inputs, int batch,
                                     int area, int pooled_count) {
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * (pooled_count + 1)) return;
  const size_t b = idx / (pooled_count + 1);
  const int j = static_cast<int>(idx % (pooled_count + 1));
  inputs[idx] = j < pooled_count ? pooled[b * pooled_count + j] : score[b] / area;
}

__global__ void silu_float_kernel(float* x, size_t count) {
  const size_t idx = thread_index();
  if (idx < count) x[idx] = silu(x[idx]);
}

// win[b] = P(margin > komi[b]) - P(margin < komi[b]), for the mover's final area margin.
__global__ void margin_win_kernel(const float* logits, const float* komi, float* win, int batch, int bins) {
  const size_t b = thread_index();
  if (b >= static_cast<size_t>(batch)) return;
  const float* l = logits + b * bins;
  float highest = l[0];
  for (int i = 1; i < bins; ++i) highest = l[i] > highest ? l[i] : highest;
  float total = 0.0f, above = 0.0f, below = 0.0f;
  for (int i = 0; i < bins; ++i) {
    const float p = expf(l[i] - highest), margin = static_cast<float>(i - bins / 2);
    total += p;
    if (margin > komi[b]) above += p;
    if (margin < komi[b]) below += p;
  }
  const float value = (above - below) / total;
  win[b] = value > 1.0f ? 1.0f : value < -1.0f ? -1.0f : value;
}

// One block per position, in shared memory: labels[b][p] = the lowest point of p's chain, or -1 on
// an empty point, and each chain root r's members at members[b][offsets[b][r] .. offsets[b][r + 1]):
// its stones as p and its liberties as -1 - p, in increasing p. (This replaced two kernels with a
// thread per position, giving byte-identical network outputs.)
__global__ void chain_setup_kernel(const short* raw, short* labels, short* offsets, short* members, int n) {
  extern __shared__ short shared[];
  const int area = n * n;
  short* s = shared;
  short* l = shared + area;
  short* off = shared + 2 * area;  // area + 1 entries
  const size_t b = blockIdx.x;
  const short* stones = raw + b * kRawPlanes * area;
  for (int p = threadIdx.x; p < area; p += blockDim.x) {
    s[p] = stones[p];
    l[p] = s[p] != 0 ? static_cast<short>(p) : static_cast<short>(-1);
  }
  __syncthreads();
  // Each stone takes the lowest label among its own, its same-colored neighbors' and its label's
  // label, until nothing changes. Labels only decrease and stay within the chain, so this ends
  // with every chain labeled by its lowest point.
  int changed;
  do {
    changed = 0;
    for (int p = threadIdx.x; p < area; p += blockDim.x) {
      if (s[p] == 0) continue;
      short best = l[p];
      if (p % n > 0 && s[p - 1] == s[p] && l[p - 1] < best) best = l[p - 1];
      if (p % n < n - 1 && s[p + 1] == s[p] && l[p + 1] < best) best = l[p + 1];
      if (p >= n && s[p - n] == s[p] && l[p - n] < best) best = l[p - n];
      if (p < area - n && s[p + n] == s[p] && l[p + n] < best) best = l[p + n];
      if (l[best] < best) best = l[best];
      if (best < l[p]) {
        l[p] = best;
        changed = 1;
      }
    }
  } while (__syncthreads_or(changed));

  short* out_labels = labels + b * area;
  for (int p = threadIdx.x; p < area; p += blockDim.x) out_labels[p] = l[p];
  // Root r's entries, in increasing p: its stones, and the empty points next to it.
  auto touches = [&](int p, int r) {
    return (p >= n && l[p - n] == r) || (p < area - n && l[p + n] == r) || (p % n > 0 && l[p - 1] == r) ||
           (p % n < n - 1 && l[p + 1] == r);
  };
  for (int r = threadIdx.x; r < area; r += blockDim.x) {
    int count = 0;
    if (l[r] == r) {
      for (int p = 0; p < area; ++p) count += l[p] == r || (l[p] < 0 && touches(p, r));
    }
    off[r + 1] = static_cast<short>(count);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    off[0] = 0;
    for (int r = 0; r < area; ++r) off[r + 1] += off[r];
  }
  __syncthreads();
  short* m = members + b * 4 * area;
  for (int r = threadIdx.x; r < area; r += blockDim.x) {
    if (l[r] != r) continue;
    int i = off[r];
    for (int p = 0; p < area; ++p) {
      if (l[p] == r) {
        m[i++] = static_cast<short>(p);
      } else if (l[p] < 0 && touches(p, r)) {
        m[i++] = static_cast<short>(-1 - p);
      }
    }
  }
  short* out_offsets = offsets + b * (area + 1);
  for (int r = threadIdx.x; r <= area; r += blockDim.x) out_offsets[r] = off[r];
}

// The distinct chains next to point p, so a chain touching it twice counts once.
__device__ inline int adjacent_chains(const short* label, int p, int n, short* out) {
  const int area = n * n;
  const int neighbors[4] = {p >= n ? p - n : -1, p < area - n ? p + n : -1, p % n > 0 ? p - 1 : -1,
                            p % n < n - 1 ? p + 1 : -1};
  int count = 0;
  for (int d = 0; d < 4; ++d) {
    if (neighbors[d] < 0 || label[neighbors[d]] < 0) continue;
    const short chain = label[neighbors[d]];
    bool seen = false;
    for (int e = 0; e < count; ++e) seen = seen || out[e] == chain;
    if (!seen) out[count++] = chain;
  }
  return count;
}

// values[b][p][j] = relu(in[b][p][j] * w[j] / rms(in[b][p])) for j < count.
__global__ void chain_values_kernel(const __half* in, const float* w, float* values, int batch,
                                    int area, int channels, int count) {
  const size_t i = thread_index() / kWarp;
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  if (i >= static_cast<size_t>(batch) * area) return;
  const __half* x = in + i * channels;
  const float scale = warp_inverse_rms(x, channels, lane, kRmsEps);
  float* o = values + i * count;
  for (int j = lane; j < count; j += kWarp) o[j] = relu(__half2float(x[j]) * scale * w[j]);
}

// summary[b][root][k*count + j], for k = log1p(stone sum), stone mean, stone max,
// log1p(liberty sum), liberty max. Rows that are not chain roots are left untouched.
__global__ void chain_summary_kernel(const short* raw, const short* labels, const short* offsets,
                                     const short* members, const float* values, __half* summary,
                                     int batch, int n, int count) {
  const size_t idx = thread_index();
  const int area = n * n;
  if (idx >= static_cast<size_t>(batch) * area * count) return;
  const int j = static_cast<int>(idx % count);
  const size_t row = idx / count;
  const int r = static_cast<int>(row % area);
  const size_t base = row - r;
  if (labels[row] != r) return;

  const size_t b = base / area;
  const short* off = offsets + b * (area + 1);
  const short* m = members + b * 4 * area;
  const float* v = values + base * count + j;
  float stone_sum = 0.0f, stone_max = 0.0f, liberty_sum = 0.0f, liberty_max = 0.0f;
  for (int i = off[r]; i < off[r + 1]; ++i) {
    const int e = m[i];
    if (e >= 0) {
      const float x = v[e * count];
      stone_sum += x;
      stone_max = x > stone_max ? x : stone_max;
    } else {
      const float x = v[(-1 - e) * count];
      liberty_sum += x;
      liberty_max = x > liberty_max ? x : liberty_max;
    }
  }

  const float size = static_cast<float>(raw[base * kRawPlanes + 2 * area + r]);
  __half* o = summary + row * kChainSummaries * count;
  o[j] = __float2half(log1pf(stone_sum));
  o[count + j] = __float2half(stone_sum / size);
  o[2 * count + j] = __float2half(stone_max);
  o[3 * count + j] = __float2half(log1pf(liberty_sum));
  o[4 * count + j] = __float2half(liberty_max);
}

// messages[b][root] = [to stones | to liberties]. A stone adds its chain's first half, and an
// empty point adds the second half of each distinct chain around it.
__global__ void chain_apply_kernel(__half* x, const short* labels, const __half* messages, int batch,
                                   int n, int channels) {
  const size_t row = thread_index() / kWarp;
  const int lane = static_cast<int>(threadIdx.x % kWarp);
  const int area = n * n;
  if (row >= static_cast<size_t>(batch) * area) return;
  const int p = static_cast<int>(row % area);
  const size_t base = row - p;
  const short* l = labels + base;
  __half* out = x + row * channels;
  if (l[p] >= 0) {
    const __half* m = messages + (base + l[p]) * 2 * channels;
    for (int c = lane; c < channels; c += kWarp) {
      out[c] = __float2half(__half2float(out[c]) + __half2float(m[c]));
    }
    return;
  }
  short chains[4];
  const int adjacent = adjacent_chains(l, p, n, chains);
  for (int e = 0; e < adjacent; ++e) {
    const __half* m = messages + (base + chains[e]) * 2 * channels + channels;
    for (int c = lane; c < channels; c += kWarp) {
      out[c] = __float2half(__half2float(out[c]) + __half2float(m[c]));
    }
  }
}

template <class T>
class DeviceArray {
 public:
  DeviceArray() = default;
  explicit DeviceArray(size_t count) { check(cudaMalloc(&ptr_, count * sizeof(T)), "cudaMalloc"); }
  explicit DeviceArray(const std::vector<T>& host) : DeviceArray(host.size()) {
    check(cudaMemcpy(ptr_, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
          "weight upload");
  }
  DeviceArray(DeviceArray&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
  DeviceArray& operator=(DeviceArray&& o) noexcept {
    std::swap(ptr_, o.ptr_);
    return *this;
  }
  ~DeviceArray() { cudaFree(ptr_); }
  T* get() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
};

template <class T>
class PinnedArray {
 public:
  explicit PinnedArray(size_t count) {
    check(cudaHostAlloc(&ptr_, count * sizeof(T), cudaHostAllocDefault), "cudaHostAlloc");
  }
  PinnedArray(const PinnedArray&) = delete;
  ~PinnedArray() { cudaFreeHost(ptr_); }
  T* get() const { return ptr_; }

 private:
  T* ptr_ = nullptr;
};

DeviceArray<__half> upload_half(const std::vector<float>& v) {
  std::vector<__half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
  return DeviceArray<__half>(h);
}

struct Conv {
  int cin, cout, k;
  DeviceArray<__half> w;  // [cout][k*k*cin], matching the im2col column order.
  DeviceArray<float> b;

  Conv(const Weights& ws, const std::string& name, int cin, int cout, int k)
      : cin(cin), cout(cout), k(k),
        w(upload_half(ws.get(name + ".w", {cout, k, k, cin}).data)),
        b(ws.get(name + ".b", {cout}).data) {}
};

struct Block {
  Conv conv1, conv2;
  DeviceArray<float> gpool;  // [channels][3*gpool_channels], empty without pooling.
  bool has_gpool;
};

struct GatedBlock {
  DeviceArray<float> norm1, norm2;
  Conv conv;
  DeviceArray<__half> gate, out;  // [2*hidden][channels] and [channels][hidden].
  bool has_chain, has_gpool;
  DeviceArray<float> chain_norm;  // Empty without a chain layer.
  DeviceArray<__half> chain_w;    // [2*channels][summaries]: to stones, then to liberties.
  DeviceArray<float> pool_norm, pool;  // Empty without global pooling.
};

int checked_features(const Weights& ws) {
  const int f = ws.input_features();
  if (f != kBaseFeatures && f != kLadderFeatures) {
    throw std::runtime_error("CudaNet: the stem has " + std::to_string(f) + " input planes, expected " +
                             std::to_string(kBaseFeatures) + " or " + std::to_string(kLadderFeatures));
  }
  return f;
}

}  // namespace

struct CudaNet::Impl {
  int n, area, max_batch;
  int c, cg, cp, co, head_channels;
  float pool_scale;
  int features;  // Input feature planes of the stem.

  cudaStream_t stream = nullptr;
  cublasHandle_t blas = nullptr;

  Conv stem, head;
  DeviceArray<float> stem_global;  // [c][kNumGlobal]
  std::vector<Block> blocks;
  DeviceArray<float> policy_global_w, policy_global_b, policy_out_w, ownership_out_w;
  float policy_out_b, ownership_out_b;

  PinnedArray<int16_t> host_raw;
  PinnedArray<float> host_global, host_policy, host_ownership, host_score;
  DeviceArray<short> raw;
  DeviceArray<float> global, per_batch, pooled, policy_global, policy, ownership, score;
  DeviceArray<__half> feat, x, y, h, head_out, cols;

  // Present only when the weights include a win head.
  bool has_win = false;
  // CUDA graphs per (batch size, win head), with DIMWIT_CUDA_GRAPHS=1. Measured on 2026-11-28 after
  // the kernel rewrite, they gave 2-6% on the network alone at small batches but nothing in search or
  // self-play (self-play 65.1k evals/s with, 66.9k without), so they are off by default.
  struct Graph {
    int uses = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::map<int, Graph> graphs;
  bool use_graphs = false;
  DeviceArray<uint8_t> blas_workspace;  // Fixed, so recording a graph never allocates.

  bool win_requested = false;  // Komi was set since the last forward, so compute the head.
  bool win_ready = false;      // The last forward computed the head.
  int win_inputs = 0, win_hidden = 0;
  float win_out_b = 0;
  DeviceArray<float> win_hidden_w, win_hidden_b, win_out_w;
  DeviceArray<float> komi, win_features, win_hidden_out, win;
  std::unique_ptr<PinnedArray<float>> host_komi, host_win;

  // Present only for version 2 weights.
  bool gated = false, has_chains = false;
  int hidden = 0, chain_channels = 0;
  std::vector<GatedBlock> gated_blocks;
  DeviceArray<float> final_norm, chain_values;
  DeviceArray<short> chain_labels, chain_offsets, chain_members;
  DeviceArray<__half> gate_out, gated_out, chain_summary, chain_messages;

  // Present only for version 2 weights with a final-margin head.
  std::unique_ptr<Conv> margin_conv;
  int margin_channels = 0, margin_inputs = 0, margin_hidden = 0, margin_bins = 0;
  DeviceArray<__half> margin_z;
  DeviceArray<float> margin_pooled, margin_features, margin_hidden_w, margin_hidden_b, margin_hidden_out;
  DeviceArray<float> margin_out_w, margin_out_b, margin_logits;

  Impl(const Weights& ws, int n, int max_batch)
      : n(n), area(n * n), max_batch(max_batch),
        c(ws.channels), cg(ws.gpool_channels), cp(ws.policy_channels),
        co(ws.ownership_channels), head_channels(2 * cp + co),
        pool_scale((n - 14) / 10.0f),
        features(checked_features(ws)),
        stem(ws, "stem", features, c, 3),
        head(ws, "head", c, head_channels, 1),
        stem_global(ws.get("stem.global.w", {c, kNumGlobal}).data),
        policy_global_w(ws.get("policy.global.w", {cp + 1, 3 * cp}).data),
        policy_global_b(ws.get("policy.global.b", {cp + 1}).data),
        policy_out_w(ws.get("policy.out.w", {cp}).data),
        ownership_out_w(ws.get("ownership.out.w", {co}).data),
        policy_out_b(ws.get("policy.out.b", {1}).data[0]),
        ownership_out_b(ws.get("ownership.out.b", {1}).data[0]),
        host_raw(static_cast<size_t>(max_batch) * kRawPlanes * area),
        host_global(static_cast<size_t>(max_batch) * kNumGlobal),
        host_policy(static_cast<size_t>(max_batch) * (area + 1)),
        host_ownership(static_cast<size_t>(max_batch) * area),
        host_score(max_batch),
        raw(static_cast<size_t>(max_batch) * kRawPlanes * area),
        global(static_cast<size_t>(max_batch) * kNumGlobal),
        per_batch(static_cast<size_t>(max_batch) * c),
        pooled(static_cast<size_t>(max_batch) * 3 * std::max(cg, cp)),
        policy_global(static_cast<size_t>(max_batch) * (cp + 1)),
        policy(static_cast<size_t>(max_batch) * (area + 1)),
        ownership(static_cast<size_t>(max_batch) * area),
        score(max_batch),
        feat(static_cast<size_t>(max_batch) * area * features),
        x(static_cast<size_t>(max_batch) * area * c),
        y(static_cast<size_t>(max_batch) * area * c),
        h(static_cast<size_t>(max_batch) * area * c),
        head_out(static_cast<size_t>(max_batch) * area * head_channels),
        cols(static_cast<size_t>(max_batch) * area * 9 * std::max(c, features)) {
    check(cudaStreamCreate(&stream), "cudaStreamCreate");
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetStream(blas, stream), "cublasSetStream");
    blas_workspace = DeviceArray<uint8_t>(kBlasWorkspaceBytes);
    check(cublasSetWorkspace(blas, blas_workspace.get(), kBlasWorkspaceBytes), "cublasSetWorkspace");
    const char* graphs_env = std::getenv("DIMWIT_CUDA_GRAPHS");
    use_graphs = graphs_env && std::string(graphs_env) == "1";

    if (ws.version == 2) {
      if (ws.has("win.hidden.w")) throw std::runtime_error("version 2 weights have no win head yet");
      load_gated(ws);
      if (ws.has("margin.out.w")) load_margin(ws);
      return;
    }

    for (int i = 0; i < ws.blocks; ++i) {
      const std::string name = "block" + std::to_string(i);
      const bool pooled_block = ws.gpool[i] != 0;
      blocks.push_back(Block{
          Conv(ws, name + ".conv1", c, c, 3), Conv(ws, name + ".conv2", c, c, 3),
          pooled_block ? DeviceArray<float>(ws.get(name + ".gpool.w", {c, 3 * cg}).data)
                       : DeviceArray<float>(),
          pooled_block});
    }

    if (ws.has("win.hidden.w")) {
      win_inputs = 2 * c + kWinExtras;
      const std::vector<int>& shape = ws.tensors.at("win.hidden.w").shape;
      if (shape.size() != 2 || shape[0] < 1 || shape[1] != win_inputs) {
        throw std::runtime_error("unexpected shape for tensor win.hidden.w");
      }
      win_hidden = shape[0];
      win_hidden_w = DeviceArray<float>(ws.get("win.hidden.w", {win_hidden, win_inputs}).data);
      win_hidden_b = DeviceArray<float>(ws.get("win.hidden.b", {win_hidden}).data);
      win_out_w = DeviceArray<float>(ws.get("win.out.w", {1, win_hidden}).data);
      win_out_b = ws.get("win.out.b", {1}).data[0];
      const size_t batch_size = static_cast<size_t>(max_batch);
      komi = DeviceArray<float>(batch_size);
      win_features = DeviceArray<float>(batch_size * win_inputs);
      win_hidden_out = DeviceArray<float>(batch_size * win_hidden);
      win = DeviceArray<float>(batch_size);
      host_komi = std::make_unique<PinnedArray<float>>(batch_size);
      host_win = std::make_unique<PinnedArray<float>>(batch_size);
      std::fill_n(host_komi->get(), batch_size, 0.0f);
      has_win = true;
    }
  }

  ~Impl() {
    for (auto& [key, g] : graphs) {
      if (g.exec) cudaGraphExecDestroy(g.exec);
    }
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
  }

  void load_gated(const Weights& ws) {
    gated = true;
    hidden = ws.hidden;
    chain_channels = ws.chain_channels;
    const int summaries = kChainSummaries * chain_channels;
    final_norm = DeviceArray<float>(ws.get("final.norm.w", {c}).data);
    for (int i = 0; i < ws.blocks; ++i) {
      const std::string name = "block" + std::to_string(i);
      const bool chained = ws.chain[i] != 0, pooled_block = ws.gpool[i] != 0;
      has_chains = has_chains || chained;
      std::vector<float> chain_weights;
      if (chained) {
        chain_weights = ws.get(name + ".chain.stones.w", {c, summaries}).data;
        const std::vector<float>& to_liberties = ws.get(name + ".chain.liberties.w", {c, summaries}).data;
        chain_weights.insert(chain_weights.end(), to_liberties.begin(), to_liberties.end());
      }
      gated_blocks.push_back(GatedBlock{
          DeviceArray<float>(ws.get(name + ".norm1.w", {c}).data),
          DeviceArray<float>(ws.get(name + ".norm2.w", {c}).data),
          Conv(ws, name + ".conv", c, c, 3),
          upload_half(ws.get(name + ".gate.w", {2 * hidden, c}).data),
          upload_half(ws.get(name + ".out.w", {c, hidden}).data),
          chained, pooled_block,
          chained ? DeviceArray<float>(ws.get(name + ".chain.norm.w", {c}).data) : DeviceArray<float>(),
          chained ? upload_half(chain_weights) : DeviceArray<__half>(),
          pooled_block ? DeviceArray<float>(ws.get(name + ".pool.norm.w", {c}).data)
                       : DeviceArray<float>(),
          pooled_block ? DeviceArray<float>(ws.get(name + ".pool.w", {c, 3 * cg}).data)
                       : DeviceArray<float>()});
    }
    const size_t rows = static_cast<size_t>(max_batch) * area;
    gate_out = DeviceArray<__half>(rows * 2 * hidden);
    gated_out = DeviceArray<__half>(rows * hidden);
    if (has_chains) {
      chain_labels = DeviceArray<short>(rows);
      chain_offsets = DeviceArray<short>(static_cast<size_t>(max_batch) * (area + 1));
      chain_members = DeviceArray<short>(rows * 4);  // Stones + 4 * empty points <= 4 * area.
      chain_values = DeviceArray<float>(rows * chain_channels);
      chain_summary = DeviceArray<__half>(rows * summaries);
      chain_messages = DeviceArray<__half>(rows * 2 * c);
      // Rows that are not roots are multiplied too, and must hold finite values.
      check(cudaMemset(chain_summary.get(), 0, rows * summaries * sizeof(__half)), "cudaMemset");
    }
  }

  void load_margin(const Weights& ws) {
    const std::vector<int>& conv_shape = ws.tensors.at("margin.conv.w").shape;
    const std::vector<int>& hidden_shape = ws.tensors.at("margin.hidden.w").shape;
    const std::vector<int>& out_shape = ws.tensors.at("margin.out.w").shape;
    if (conv_shape.size() != 4 || hidden_shape.size() != 2 || out_shape.size() != 2) {
      throw std::runtime_error("unexpected shape for the final-margin head");
    }
    margin_channels = conv_shape[0];
    margin_inputs = 3 * margin_channels + 1;
    margin_hidden = hidden_shape[0];
    margin_bins = out_shape[0];
    if (margin_bins % 2 == 0) throw std::runtime_error("the final-margin head needs an odd bin count");
    margin_conv = std::make_unique<Conv>(ws, "margin.conv", c, margin_channels, 1);
    margin_hidden_w = DeviceArray<float>(ws.get("margin.hidden.w", {margin_hidden, margin_inputs}).data);
    margin_hidden_b = DeviceArray<float>(ws.get("margin.hidden.b", {margin_hidden}).data);
    margin_out_w = DeviceArray<float>(ws.get("margin.out.w", {margin_bins, margin_hidden}).data);
    margin_out_b = DeviceArray<float>(ws.get("margin.out.b", {margin_bins}).data);
    const size_t batch_size = static_cast<size_t>(max_batch);
    margin_z = DeviceArray<__half>(batch_size * area * margin_channels);
    margin_pooled = DeviceArray<float>(batch_size * 3 * margin_channels);
    margin_features = DeviceArray<float>(batch_size * margin_inputs);
    margin_hidden_out = DeviceArray<float>(batch_size * margin_hidden);
    margin_logits = DeviceArray<float>(batch_size * margin_bins);
    komi = DeviceArray<float>(batch_size);
    win = DeviceArray<float>(batch_size);
    host_komi = std::make_unique<PinnedArray<float>>(batch_size);
    host_win = std::make_unique<PinnedArray<float>>(batch_size);
    std::fill_n(host_komi->get(), batch_size, 0.0f);
    has_win = true;
  }

  // Reads z from h and the score from the head outputs.
  void margin_win(int batch) {
    const size_t rows = static_cast<size_t>(batch) * area;
    check(cudaMemcpyAsync(komi.get(), host_komi->get(), batch * sizeof(float),
                          cudaMemcpyHostToDevice, stream), "komi upload");
    seed_output_kernel<<<blocks_for(rows * margin_channels), kThreads, 0, stream>>>(
        margin_z.get(), margin_conv->b.get(), nullptr, nullptr, batch, area, margin_channels);
    gemm(margin_conv->w.get(), margin_channels, c, h.get(), margin_z.get(), batch, true);
    pool_kernel<<<blocks_for(static_cast<size_t>(batch) * margin_channels), kThreads, 0, stream>>>(
        margin_z.get(), margin_pooled.get(), batch, area, margin_channels, 0, margin_channels, pool_scale);
    margin_inputs_kernel<<<blocks_for(static_cast<size_t>(batch) * margin_inputs), kThreads, 0, stream>>>(
        margin_pooled.get(), score.get(), margin_features.get(), batch, area, 3 * margin_channels);
    linear(margin_features.get(), margin_hidden_w, margin_hidden_b.get(), margin_hidden_out.get(), batch,
           margin_inputs, margin_hidden);
    const size_t hidden_values = static_cast<size_t>(batch) * margin_hidden;
    silu_float_kernel<<<blocks_for(hidden_values), kThreads, 0, stream>>>(margin_hidden_out.get(), hidden_values);
    linear(margin_hidden_out.get(), margin_out_w, margin_out_b.get(), margin_logits.get(), batch, margin_hidden,
           margin_bins);
    margin_win_kernel<<<blocks_for(batch), kThreads, 0, stream>>>(margin_logits.get(), komi.get(), win.get(),
                                                                  batch, margin_bins);
    check(cudaMemcpyAsync(host_win->get(), win.get(), batch * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "win download");
  }

  // out[rows][cout] += a[rows][cin] * w[cout][cin]^T, or replaces out if not accumulating.
  void gemm(const __half* w, int cout, int cin, const __half* a, __half* out, int batch,
            bool accumulate) {
    const __half one = __float2half(1.0f), zero = __float2half(0.0f);
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, cout, batch * area, cin, &one, w, CUDA_R_16F,
                       cin, a, CUDA_R_16F, cin, accumulate ? &one : &zero, out, CUDA_R_16F, cout,
                       CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx");
  }

  void rms(const __half* in, const DeviceArray<float>& w, __half* out, int batch, int out_channels,
           bool apply_silu) {
    rms_kernel<<<warp_blocks_for(static_cast<size_t>(batch) * area), kThreads, 0, stream>>>(
        in, w.get(), out, batch, area, c, out_channels, apply_silu);
  }

  void chain_layer(const GatedBlock& block, int batch) {
    const size_t rows = static_cast<size_t>(batch) * area;
    const int summaries = kChainSummaries * chain_channels;
    chain_values_kernel<<<warp_blocks_for(rows), kThreads, 0, stream>>>(
        x.get(), block.chain_norm.get(), chain_values.get(), batch, area, c, chain_channels);
    chain_summary_kernel<<<blocks_for(rows * chain_channels), kThreads, 0, stream>>>(
        raw.get(), chain_labels.get(), chain_offsets.get(), chain_members.get(), chain_values.get(),
        chain_summary.get(), batch, n, chain_channels);
    gemm(block.chain_w.get(), 2 * c, summaries, chain_summary.get(), chain_messages.get(), batch, false);
    chain_apply_kernel<<<warp_blocks_for(rows), kThreads, 0, stream>>>(
        x.get(), chain_labels.get(), chain_messages.get(), batch, n, c);
  }

  void forward_gated(int batch) {
    const size_t rows = static_cast<size_t>(batch) * area;
    check(cudaMemcpyAsync(raw.get(), host_raw.get(), rows * kRawPlanes * sizeof(int16_t),
                          cudaMemcpyHostToDevice, stream), "input upload");
    check(cudaMemcpyAsync(global.get(), host_global.get(), batch * kNumGlobal * sizeof(float),
                          cudaMemcpyHostToDevice, stream), "input upload");

    encode_kernel<<<blocks_for(rows), kThreads, 0, stream>>>(raw.get(), feat.get(), batch, area, features);
    linear(global.get(), stem_global, nullptr, per_batch.get(), batch, kNumGlobal, c);
    conv(stem, feat.get(), x.get(), batch, nullptr, per_batch.get());  // The inputs are not negative.
    if (has_chains) {
      chain_setup_kernel<<<batch, 128, (3 * area + 1) * sizeof(short), stream>>>(
          raw.get(), chain_labels.get(), chain_offsets.get(), chain_members.get(), n);
    }

    for (const GatedBlock& block : gated_blocks) {
      // x += conv(silu(norm1(x)))
      rms(x.get(), block.norm1, h.get(), batch, c, true);
      if (c % 8 == 0) {
        im2col_raw8_kernel<<<blocks_for(rows * 9 * c / 8), kThreads, 0, stream>>>(h.get(), cols.get(), batch,
                                                                                n, c, 3);
      } else {
        im2col_raw_kernel<<<blocks_for(rows * 9 * c), kThreads, 0, stream>>>(h.get(), cols.get(), batch,
                                                                             n, c, 3);
      }
      add_bias_kernel<<<blocks_for(rows * c), kThreads, 0, stream>>>(x.get(), block.conv.b.get(),
                                                                     batch, area, c);
      gemm(block.conv.w.get(), c, 9 * c, cols.get(), x.get(), batch, true);

      // x += out(silu(gate) * value), with [gate | value] = linear(norm2(x))
      rms(x.get(), block.norm2, h.get(), batch, c, false);
      gemm(block.gate.get(), 2 * hidden, c, h.get(), gate_out.get(), batch, false);
      swiglu_kernel<<<blocks_for(rows * hidden), kThreads, 0, stream>>>(gate_out.get(), gated_out.get(),
                                                                        batch, area, hidden);
      gemm(block.out.get(), c, hidden, gated_out.get(), x.get(), batch, true);

      if (block.has_chain) chain_layer(block, batch);
      if (block.has_gpool) {
        rms(x.get(), block.pool_norm, h.get(), batch, cg, false);
        pool_raw_kernel<<<blocks_for(static_cast<size_t>(batch) * cg), kThreads, 0, stream>>>(
            h.get(), pooled.get(), batch, area, cg, pool_scale);
        linear(pooled.get(), block.pool, nullptr, per_batch.get(), batch, 3 * cg, c);
        add_per_batch_kernel<<<blocks_for(rows * c), kThreads, 0, stream>>>(
            x.get(), per_batch.get(), batch, area, c);
      }
    }

    // head = bias + linear(silu(final_norm(x)))
    rms(x.get(), final_norm, h.get(), batch, c, true);
    seed_output_kernel<<<blocks_for(rows * head_channels), kThreads, 0, stream>>>(
        head_out.get(), head.b.get(), nullptr, nullptr, batch, area, head_channels);
    gemm(head.w.get(), head_channels, c, h.get(), head_out.get(), batch, true);

    head_outputs(batch);
    if (win_ready) margin_win(batch);
    download_outputs(batch);
  }

  // out = bias + relu(skip) + per_batch + conv(relu(in))
  void conv(const Conv& layer, const __half* in, __half* out, int batch, const __half* skip,
            const float* extra) {
    const size_t rows = static_cast<size_t>(batch) * area;
    const int k_dim = layer.k * layer.k * layer.cin;
    im2col_kernel<<<blocks_for(rows * k_dim), kThreads, 0, stream>>>(in, cols.get(), batch, n,
                                                                     layer.cin, layer.k);
    seed_output_kernel<<<blocks_for(rows * layer.cout), kThreads, 0, stream>>>(
        out, layer.b.get(), skip, extra, batch, area, layer.cout);
    // Row-major out[rows][cout] += cols[rows][k_dim] * w[cout][k_dim]^T, which in
    // cuBLAS's column-major terms is OUT(cout x rows) += W^T(cout x k_dim) * COLS(k_dim x rows).
    const __half one = __float2half(1.0f);
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, layer.cout, static_cast<int>(rows), k_dim,
                       &one, layer.w.get(), CUDA_R_16F, k_dim, cols.get(), CUDA_R_16F, k_dim, &one,
                       out, CUDA_R_16F, layer.cout, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx");
  }

  void pool(const __half* in, int channels, int first, int count, int batch) {
    pool_kernel<<<blocks_for(static_cast<size_t>(batch) * count), kThreads, 0, stream>>>(
        in, pooled.get(), batch, area, channels, first, count, pool_scale);
  }

  void linear(const float* in, const DeviceArray<float>& w, const float* bias, float* out,
              int batch, int nin, int nout) {
    linear_kernel<<<warp_blocks_for(static_cast<size_t>(batch) * nout), kThreads, 0, stream>>>(
        in, w.get(), bias, out, batch, nin, nout);
  }

  // From head_out: the policy, ownership and score.
  void head_outputs(int batch) {
    const size_t rows = static_cast<size_t>(batch) * area;
    pool(head_out.get(), head_channels, cp, cp, batch);
    linear(pooled.get(), policy_global_w, policy_global_b.get(), policy_global.get(), batch,
           3 * cp, cp + 1);
    policy_kernel<<<blocks_for(static_cast<size_t>(batch) * (area + 1)), kThreads, 0, stream>>>(
        head_out.get(), policy_global.get(), policy_out_w.get(), policy_out_b, policy.get(),
        batch, area, head_channels, cp);
    ownership_kernel<<<blocks_for(rows), kThreads, 0, stream>>>(
        head_out.get(), ownership_out_w.get(), ownership_out_b, ownership.get(), batch, area,
        head_channels, 2 * cp, co);
    score_kernel<<<blocks_for(batch), kThreads, 0, stream>>>(ownership.get(), score.get(), batch,
                                                             area);
  }

  void download_outputs(int batch) {
    const size_t rows = static_cast<size_t>(batch) * area;
    check(cudaMemcpyAsync(host_policy.get(), policy.get(),
                          static_cast<size_t>(batch) * (area + 1) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
    check(cudaMemcpyAsync(host_ownership.get(), ownership.get(), rows * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
    check(cudaMemcpyAsync(host_score.get(), score.get(), batch * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
  }

  // Runs a forward pass: uploads, network and downloads, all queued on the stream. The first
  // use of a batch size (and win head) runs directly; the second records a CUDA graph, which
  // later uses replay, saving most of the per-kernel launch cost.
  void forward(int batch) {
    if (batch <= 0 || batch > max_batch) throw std::runtime_error("CudaNet: bad batch size");
    win_ready = has_win && win_requested;
    win_requested = false;
    if (use_graphs) {
      Graph& g = graphs[2 * batch + (win_ready ? 1 : 0)];
      if (g.exec) {
        check(cudaGraphLaunch(g.exec, stream), "graph launch");
      } else if (g.uses++ == 0) {
        enqueue(batch);
      } else if (!record(batch, g)) {
        use_graphs = false;  // Recording failed: run without graphs from now on.
        std::fprintf(stderr, "CudaNet: recording a CUDA graph failed; running without graphs\n");
        enqueue(batch);
      }
    } else {
      enqueue(batch);
    }
    check(cudaStreamSynchronize(stream), "forward");
  }

  bool record(int batch, Graph& g) {
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    try {
      enqueue(batch);
    } catch (const std::exception&) {
      cudaStreamEndCapture(stream, &graph);
      if (graph) cudaGraphDestroy(graph);
      cudaGetLastError();
      return false;
    }
    const bool captured = cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph;
    const bool ready = captured && cudaGraphInstantiate(&g.exec, graph, 0) == cudaSuccess;
    if (graph) cudaGraphDestroy(graph);
    if (!ready) {
      g.exec = nullptr;
      cudaGetLastError();
      return false;
    }
    check(cudaGraphLaunch(g.exec, stream), "graph launch");
    return true;
  }

  void enqueue(int batch) {
    if (gated) {
      forward_gated(batch);
      return;
    }
    const size_t rows = static_cast<size_t>(batch) * area;
    check(cudaMemcpyAsync(raw.get(), host_raw.get(), rows * kRawPlanes * sizeof(int16_t),
                          cudaMemcpyHostToDevice, stream), "input upload");
    check(cudaMemcpyAsync(global.get(), host_global.get(), batch * kNumGlobal * sizeof(float),
                          cudaMemcpyHostToDevice, stream), "input upload");

    encode_kernel<<<blocks_for(rows), kThreads, 0, stream>>>(raw.get(), feat.get(), batch, area, features);
    linear(global.get(), stem_global, nullptr, per_batch.get(), batch, kNumGlobal, c);
    conv(stem, feat.get(), x.get(), batch, nullptr, per_batch.get());

    __half* cur = x.get();
    __half* next = y.get();
    for (const Block& block : blocks) {
      conv(block.conv1, cur, h.get(), batch, nullptr, nullptr);
      if (block.has_gpool) {
        pool(h.get(), c, 0, cg, batch);
        linear(pooled.get(), block.gpool, nullptr, per_batch.get(), batch, 3 * cg, c);
        add_per_batch_kernel<<<blocks_for(rows * c), kThreads, 0, stream>>>(
            h.get(), per_batch.get(), batch, area, c);
      }
      conv(block.conv2, h.get(), next, batch, cur, nullptr);
      std::swap(cur, next);
    }

    // Head channels: [policy | policy-global | ownership].
    conv(head, cur, head_out.get(), batch, nullptr, nullptr);
    head_outputs(batch);

    if (win_ready) {
      check(cudaMemcpyAsync(komi.get(), host_komi->get(), batch * sizeof(float),
                            cudaMemcpyHostToDevice, stream), "komi upload");
      win_pool_kernel<<<blocks_for(static_cast<size_t>(batch) * c), kThreads, 0, stream>>>(
          cur, win_features.get(), batch, area, c, win_inputs);
      win_extra_kernel<<<blocks_for(batch), kThreads, 0, stream>>>(
          raw.get(), score.get(), komi.get(), win_features.get(), batch, area, c, win_inputs,
          pool_scale);
      linear(win_features.get(), win_hidden_w, win_hidden_b.get(), win_hidden_out.get(), batch,
             win_inputs, win_hidden);
      win_out_kernel<<<blocks_for(batch), kThreads, 0, stream>>>(
          win_hidden_out.get(), win_out_w.get(), win_out_b, win.get(), batch, win_hidden);
      check(cudaMemcpyAsync(host_win->get(), win.get(), batch * sizeof(float),
                            cudaMemcpyDeviceToHost, stream), "win download");
    }

    download_outputs(batch);
  }
};

CudaNet::CudaNet(const Weights& weights, int board_size, int max_batch)
    : impl_(std::make_unique<Impl>(weights, board_size, max_batch)) {}
CudaNet::~CudaNet() = default;

int CudaNet::board_size() const { return impl_->n; }
int CudaNet::max_batch() const { return impl_->max_batch; }
int16_t* CudaNet::spatial(int i) {
  return impl_->host_raw.get() + static_cast<size_t>(i) * kRawPlanes * impl_->area;
}
float* CudaNet::global(int i) { return impl_->host_global.get() + i * kNumGlobal; }
void CudaNet::forward(int batch) { impl_->forward(batch); }
const float* CudaNet::policy(int i) const {
  return impl_->host_policy.get() + static_cast<size_t>(i) * (impl_->area + 1);
}
const float* CudaNet::ownership(int i) const {
  return impl_->host_ownership.get() + static_cast<size_t>(i) * impl_->area;
}
float CudaNet::score(int i) const { return impl_->host_score.get()[i]; }
bool CudaNet::has_win() const { return impl_->has_win; }
bool CudaNet::ladder_inputs() const { return impl_->features == kLadderFeatures; }
void CudaNet::set_komi(int i, float komi_for_mover) {
  if (!impl_->has_win) throw std::logic_error("CudaNet: these weights have no win head");
  impl_->host_komi->get()[i] = komi_for_mover;
  impl_->win_requested = true;
}
float CudaNet::win(int i) const {
  if (!impl_->win_ready) throw std::logic_error("CudaNet: the last forward computed no win head");
  return impl_->host_win->get()[i];
}

}  // namespace nn
