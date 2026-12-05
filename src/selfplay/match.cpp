#include <algorithm>
#include "selfplay/match.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "go/board.h"
#include "nn/cuda_net.h"
#include "nn/features.h"

namespace selfplay {
namespace {

struct Slot {
  Slot(const search::Params& a, const search::Params& b, int n, uint64_t seed)
      : searches{search::Search(a, n, seed), search::Search(b, n, seed ^ 0x5555ULL)},
        rng(seed ^ 0x9E3779B97F4A7C15ULL) {}

  std::array<search::Search, 2> searches;  // Index 0 belongs to network A.
  std::mt19937_64 rng;
  int game = -1;
  int side = 0;  // Which network is to move.
  int symmetry = 0;
  bool a_is_black = true, in_game = false, retired = false;

  int side_for(go::Color c) const { return (c == go::kBlack) == a_is_black ? 0 : 1; }
};

class MatchRunner {
 public:
  MatchRunner(const nn::Weights& a, const nn::Weights& b, const MatchConfig& cfg)
      : a_(a),
        b_(b),
        cfg_(cfg),
        n_(cfg.board_size),
        max_moves_(cfg.max_moves_per_point * cfg.board_size * cfg.board_size),
        total_games_(2 * cfg.pairs),
        margins_(total_games_, 0),
        results_(total_games_, 0),
        moves_(total_games_, 0),
        capped_(total_games_, 0),
        done_(total_games_, 0) {}

  MatchResult run() {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int i = 0; i < cfg_.workers; ++i) threads.emplace_back([this, i] { worker(i); });
    for (auto& t : threads) t.join();
    if (error_) std::rethrow_exception(error_);

    MatchResult r = summarize(total_games_);
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return r;
  }

 private:
  // The result of the first `games` games (an even number), which must all be over.
  MatchResult summarize(int games) const {
    const int pairs = games / 2;
    MatchResult r;
    r.games = games;
    double sum = 0, total_moves = 0;
    for (int g = 0; g < games; ++g) {
      sum += margins_[g];
      total_moves += moves_[g];
      r.capped += capped_[g];
      r.wins_a += results_[g] > 0;
      r.wins_b += results_[g] < 0;
      r.draws += results_[g] == 0;
    }
    r.mean_margin_a = sum / games;
    r.mean_moves = total_moves / games;

    r.win_rate_a = (r.wins_a + 0.5 * r.draws) / games;

    double squares = 0, win_squares = 0;
    for (int p = 0; p < pairs; ++p) {
      const double pair = (margins_[2 * p] + margins_[2 * p + 1]) / 2.0;
      squares += (pair - r.mean_margin_a) * (pair - r.mean_margin_a);
      const double wins = 0.5 + (results_[2 * p] + results_[2 * p + 1]) / 4.0;
      win_squares += (wins - r.win_rate_a) * (wins - r.win_rate_a);
    }
    if (pairs > 1) {
      r.standard_error = std::sqrt(squares / (pairs - 1) / pairs);
      r.win_rate_error = std::sqrt(win_squares / (pairs - 1) / pairs);
    }
    return r;
  }

  // Marks a game as over. The lock also makes its result visible to the thread that prints.
  void report_progress(int game) {
    std::lock_guard<std::mutex> lock(progress_mutex_);
    done_[game] = 1;
    while (finished_prefix_ < total_games_ && done_[finished_prefix_]) {
      ++finished_prefix_;
      if (finished_prefix_ % cfg_.progress != 0 || finished_prefix_ == total_games_) continue;
      const MatchResult r = summarize(finished_prefix_);
      std::printf("after %d of %d games: A vs B %+.2f +/- %.2f points per game, W-L-D %d-%d-%d\n", r.games,
                  total_games_, r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws);
      std::fflush(stdout);
    }
  }

  void worker(int index) {
    try {
      nn::CudaNet net_a(a_, n_, cfg_.batch), net_b(b_, n_, cfg_.batch);
      const std::array<nn::CudaNet*, 2> nets = {&net_a, &net_b};
      const nn::Symmetries symmetries(n_);
      std::vector<std::unique_ptr<Slot>> slots;
      for (int i = 0; i < cfg_.batch; ++i) {
        const uint64_t seed = cfg_.seed * 1000003ULL + static_cast<uint64_t>(index) * 65537ULL + i;
        slots.push_back(std::make_unique<Slot>(cfg_.search, cfg_.search_b, n_, seed));
        slots.back()->searches[0].set_utility({cfg_.win_weight, a_.win_scale(), cfg_.komi});
        slots.back()->searches[1].set_utility({cfg_.win_weight, b_.win_scale(), cfg_.komi});
      }

      std::array<std::vector<Slot*>, 2> pending;
      while (!stop_.load(std::memory_order_relaxed)) {
        pending[0].clear();
        pending[1].clear();
        for (auto& slot : slots) {
          if (!prepare(*slot)) continue;
          auto& list = pending[slot->side];
          const int b = static_cast<int>(list.size());
          slot->symmetry = static_cast<int>(slot->rng() % nn::kNumSymmetries);
          const search::Search& s = slot->searches[slot->side];
          nn::encode_raw(s.leaf_game(), s.leaf_superko(), symmetries.get(slot->symmetry),
                         nets[slot->side]->spatial(b), nets[slot->side]->global(b),
                         nets[slot->side]->ladder_inputs());
          if (cfg_.win_weight > 0) {
            nets[slot->side]->set_komi(
                b, static_cast<float>(s.utility().komi_for(s.leaf_game().to_move())));
          }
          list.push_back(slot.get());
        }
        if (pending[0].empty() && pending[1].empty()) break;
        for (int side = 0; side < 2; ++side) {
          const int batch = static_cast<int>(pending[side].size());
          if (batch == 0) continue;
          nets[side]->forward(batch);
          for (int b = 0; b < batch; ++b) {
            Slot* slot = pending[side][b];
            slot->searches[side].apply_evaluation(
                nets[side]->policy(b), symmetries.get(slot->symmetry), nets[side]->score(b),
                cfg_.win_weight > 0 ? nets[side]->win(b) : 0.0f);
          }
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex_);
      if (!error_) error_ = std::current_exception();
      stop_ = true;
    }
  }

  bool prepare(Slot& s) {
    while (!s.retired) {
      if (!s.in_game && !start_game(s)) {
        s.retired = true;
        break;
      }
      if (s.searches[s.side].next_leaf()) return true;
      finish_move(s);
    }
    return false;
  }

  bool start_game(Slot& s) {
    const int game = next_game_.fetch_add(1);
    if (game >= total_games_) return false;
    s.game = game;
    s.a_is_black = game % 2 == 0;

    // Both games of a pair share a seed, so they start from the same opening.
    std::mt19937_64 opening_rng(cfg_.seed * 7919ULL + static_cast<uint64_t>(game / 2));
    go::Game position(n_, 0.0);
    std::vector<go::Point> legal;
    go::PointMask superko;
    const auto is_low = [this](go::Point p) {
      const int x = p % go::kStride - 1, y = p / go::kStride - 1;
      return std::min({x, y, n_ - 1 - x, n_ - 1 - y}) < 2;  // First or second line.
    };
    for (int i = 0; i < cfg_.opening_moves; ++i) {
      position.classify_moves(legal, superko);
      if (cfg_.high_openings) legal.erase(std::remove_if(legal.begin(), legal.end(), is_low), legal.end());
      if (legal.empty()) break;
      position.play(legal[opening_rng() % legal.size()]);
    }
    s.searches[0].set_root(position);
    s.searches[1].set_root(position);
    s.in_game = true;
    begin_search(s);
    return true;
  }

  void begin_search(Slot& s) {
    s.side = s.side_for(s.searches[0].root_game().to_move());
    const int visits = s.side == 1 && cfg_.visits_b > 0 ? cfg_.visits_b : cfg_.visits;
    s.searches[s.side].begin(visits, false);
  }

  void finish_move(Slot& s) {
    const go::Point move = s.searches[s.side].choose_move(0.0);
    s.searches[0].advance(move);
    s.searches[1].advance(move);
    const go::Game& game = s.searches[0].root_game();
    if (game.is_over() || game.move_count() >= max_moves_) {
      const int black = game.board().area_score();
      margins_[s.game] = s.a_is_black ? black : -black;
      const double after_komi = s.a_is_black ? black - cfg_.komi : cfg_.komi - black;
      results_[s.game] = after_komi > 0 ? 1 : after_komi < 0 ? -1 : 0;
      moves_[s.game] = game.move_count();
      capped_[s.game] = game.is_over() ? 0 : 1;
      if (cfg_.progress > 0) report_progress(s.game);
      s.in_game = false;
    } else {
      begin_search(s);
    }
  }

  const nn::Weights& a_;
  const nn::Weights& b_;
  const MatchConfig& cfg_;
  const int n_, max_moves_, total_games_;
  // Each game index is written by exactly one thread.
  std::vector<int> margins_, results_, moves_, capped_;  // results_: 1, 0 or -1 for A.
  std::mutex progress_mutex_;  // Guards done_ and finished_prefix_.
  std::vector<char> done_;
  int finished_prefix_ = 0;  // Games 0 to finished_prefix_ - 1 are all over.
  std::atomic<int> next_game_{0};
  std::atomic<bool> stop_{false};
  std::mutex error_mutex_;
  std::exception_ptr error_;
};

}  // namespace

MatchResult play_match(const nn::Weights& a, const nn::Weights& b, const MatchConfig& cfg) {
  MatchRunner runner(a, b, cfg);
  return runner.run();
}

}  // namespace selfplay
