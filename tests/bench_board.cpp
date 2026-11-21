// Single-threaded random-playout speed, including superko checks on each move.
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "go/board.h"

using namespace go;

int main() {
  std::mt19937_64 rng(1);
  for (int n : {9, 13, 19}) {
    std::vector<Point> points;
    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) points.push_back(make_point(x, y));
    }
    long moves = 0, games = 0;
    const auto start = std::chrono::steady_clock::now();
    double elapsed = 0;
    while (elapsed < 2.0) {
      Game g(n, 7.5);
      const int limit = 3 * n * n;
      while (!g.is_over() && g.move_count() < limit) {
        // Random scan order from a random start; pass if nothing is legal.
        const size_t start_at = rng() % points.size();
        Point chosen = kPass;
        for (size_t i = 0; i < points.size(); ++i) {
          const Point p = points[(start_at + i) % points.size()];
          if (g.is_legal(p)) {
            chosen = p;
            break;
          }
        }
        g.play(chosen);
        ++moves;
      }
      ++games;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    std::printf("%2dx%-2d %8.0f games/s %10.0f moves/s\n", n, n, games / elapsed, moves / elapsed);
  }
  return 0;
}
