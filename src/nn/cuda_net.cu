// Activations are half precision, laid out [batch][point][channel], and stored
// before their ReLU: every reader applies the ReLU itself. A convolution is one
// im2col kernel, one kernel that seeds the output with bias (+ skip connection),
// and one cuBLAS matrix multiply that accumulates into it.
#include "nn/cuda_net.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "nn/features.h"

namespace nn {
namespace {

constexpr int kFeatures = 21;
constexpr int kWinExtras = 4;
constexpr int kThreads = 256;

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

// raw: [batch][4][area] -> feat: [batch][area][kFeatures]
__global__ void encode_kernel(const short* raw, __half* feat, int batch, int area) {
  const size_t i = thread_index();
  if (i >= static_cast<size_t>(batch) * area) return;
  const int p = static_cast<int>(i % area);
  const short* r = raw + (i / area) * 4 * area;
  const int stone = r[p], libs = r[area + p], size = r[2 * area + p], ko = r[3 * area + p];
  __half* f = feat + i * kFeatures;
  for (int j = 0; j < kFeatures; ++j) f[j] = __float2half(0.0f);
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
  const size_t idx = thread_index();
  if (idx >= static_cast<size_t>(batch) * nout) return;
  const int o = static_cast<int>(idx % nout);
  const float* x = in + idx / nout * nin;
  const float* wr = w + static_cast<size_t>(o) * nin;
  float acc = bias ? bias[o] : 0.0f;
  for (int i = 0; i < nin; ++i) acc += wr[i] * x[i];
  out[idx] = acc;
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
  const short* stones = raw + b * 4 * area;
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

}  // namespace

struct CudaNet::Impl {
  int n, area, max_batch;
  int c, cg, cp, co, head_channels;
  float pool_scale;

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
  bool win_requested = false;  // Komi was set since the last forward, so compute the head.
  bool win_ready = false;      // The last forward computed the head.
  int win_inputs = 0, win_hidden = 0;
  float win_out_b = 0;
  DeviceArray<float> win_hidden_w, win_hidden_b, win_out_w;
  DeviceArray<float> komi, win_features, win_hidden_out, win;
  std::unique_ptr<PinnedArray<float>> host_komi, host_win;

  Impl(const Weights& ws, int n, int max_batch)
      : n(n), area(n * n), max_batch(max_batch),
        c(ws.channels), cg(ws.gpool_channels), cp(ws.policy_channels),
        co(ws.ownership_channels), head_channels(2 * cp + co),
        pool_scale((n - 14) / 10.0f),
        stem(ws, "stem", kFeatures, c, 3),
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
        feat(static_cast<size_t>(max_batch) * area * kFeatures),
        x(static_cast<size_t>(max_batch) * area * c),
        y(static_cast<size_t>(max_batch) * area * c),
        h(static_cast<size_t>(max_batch) * area * c),
        head_out(static_cast<size_t>(max_batch) * area * head_channels),
        cols(static_cast<size_t>(max_batch) * area * 9 * std::max(c, kFeatures)) {
    check(cudaStreamCreate(&stream), "cudaStreamCreate");
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetStream(blas, stream), "cublasSetStream");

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
    if (blas) cublasDestroy(blas);
    if (stream) cudaStreamDestroy(stream);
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
    linear_kernel<<<blocks_for(static_cast<size_t>(batch) * nout), kThreads, 0, stream>>>(
        in, w.get(), bias, out, batch, nin, nout);
  }

  void forward(int batch) {
    if (batch <= 0 || batch > max_batch) throw std::runtime_error("CudaNet: bad batch size");
    const size_t rows = static_cast<size_t>(batch) * area;
    check(cudaMemcpyAsync(raw.get(), host_raw.get(), rows * kRawPlanes * sizeof(int16_t),
                          cudaMemcpyHostToDevice, stream), "input upload");
    check(cudaMemcpyAsync(global.get(), host_global.get(), batch * kNumGlobal * sizeof(float),
                          cudaMemcpyHostToDevice, stream), "input upload");

    encode_kernel<<<blocks_for(rows), kThreads, 0, stream>>>(raw.get(), feat.get(), batch, area);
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

    win_ready = has_win && win_requested;
    win_requested = false;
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

    check(cudaMemcpyAsync(host_policy.get(), policy.get(),
                          static_cast<size_t>(batch) * (area + 1) * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
    check(cudaMemcpyAsync(host_ownership.get(), ownership.get(), rows * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
    check(cudaMemcpyAsync(host_score.get(), score.get(), batch * sizeof(float),
                          cudaMemcpyDeviceToHost, stream), "output download");
    check(cudaStreamSynchronize(stream), "forward");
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
