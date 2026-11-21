// Runs the CUDA network on positions from random games and dumps inputs and
// outputs, so python/tools/check_parity.py can compare them with PyTorch.
// Usage: nn_parity <weights> <dump>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <vector>

#include "go/board.h"
#include "nn/cuda_net.h"
#include "nn/features.h"
#include "nn/weights.h"

using namespace go;

namespace {

// Fills the batch with positions from all phases of random games.
void fill_batch(nn::CudaNet& net, int batch, std::mt19937_64& rng) {
  const int n = net.board_size();
  std::vector<Point> legal;
  int filled = 0;
  while (filled < batch) {
    Game game(n, 0.0);
    while (!game.is_over() && game.move_count() < 3 * n * n && filled < batch) {
      if (rng() % 4 == 0) {
        nn::encode_raw(game, net.spatial(filled), net.global(filled));
        ++filled;
      }
      legal.clear();
      for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
          const Point p = make_point(x, y);
          if (game.is_legal(p)) legal.push_back(p);
        }
      }
      const bool pass = legal.empty() || rng() % 20 == 0;
      game.play(pass ? kPass : legal[rng() % legal.size()]);
    }
  }
}

template <class T>
void write(std::ofstream& out, const T* data, size_t count) {
  out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

void dump_size(const nn::Weights& weights, int n, int batch, std::ofstream& out,
               std::mt19937_64& rng) {
  nn::CudaNet net(weights, n, batch);
  const int area = n * n;
  fill_batch(net, batch, rng);
  net.forward(batch);

  const int32_t header[2] = {n, batch};
  write(out, header, 2);
  write(out, net.spatial(0), static_cast<size_t>(batch) * nn::kRawPlanes * area);
  write(out, net.global(0), static_cast<size_t>(batch) * nn::kNumGlobal);
  write(out, net.policy(0), static_cast<size_t>(batch) * (area + 1));
  write(out, net.ownership(0), static_cast<size_t>(batch) * area);
  std::vector<float> scores(batch);
  for (int i = 0; i < batch; ++i) scores[i] = net.score(i);
  write(out, scores.data(), scores.size());

  // A position must evaluate the same alone as inside a full batch.
  std::vector<float> full_policy(net.policy(0), net.policy(0) + (area + 1));
  std::vector<float> full_ownership(net.ownership(0), net.ownership(0) + area);
  net.forward(1);
  double worst = 0;
  for (int i = 0; i <= area; ++i) worst = std::max<double>(worst, std::fabs(net.policy(0)[i] - full_policy[i]));
  for (int i = 0; i < area; ++i) worst = std::max<double>(worst, std::fabs(net.ownership(0)[i] - full_ownership[i]));
  std::printf("%2dx%-2d batch-of-1 vs full batch: max logit difference %.2e\n", n, n, worst);
}

void bench(const nn::Weights& weights, int n, int batch, std::mt19937_64& rng) {
  nn::CudaNet net(weights, n, batch);
  fill_batch(net, batch, rng);
  net.forward(batch);  // Warm up.
  const auto start = std::chrono::steady_clock::now();
  long evals = 0;
  double elapsed = 0;
  while (elapsed < 2.0) {
    net.forward(batch);
    evals += batch;
    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
  std::printf("%2dx%-2d batch %-5d %9.0f positions/s\n", n, n, batch, evals / elapsed);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <weights> <dump>\n", argv[0]);
    return 2;
  }
  try {
    const nn::Weights weights = nn::Weights::load(argv[1]);
    std::mt19937_64 rng(7);
    std::ofstream out(argv[2], std::ios::binary);
    for (int n : {5, 9, 13, 19}) dump_size(weights, n, 64, out, rng);
    const int32_t end[2] = {0, 0};
    write(out, end, 2);
    out.close();
    if (!out) throw std::runtime_error("failed to write dump");
    for (int batch : {64, 256, 1024}) bench(weights, 9, batch, rng);
    bench(weights, 19, 256, rng);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
