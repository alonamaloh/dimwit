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
  explicit Slot(uint64_t seed) : rng(seed ^ 0x9E3779B97F4A7C15ULL) {}

  // Index 0 belongs to player A. Made at each game's start, with its pairing's settings.
  std::array<std::unique_ptr<search::Search>, 2> searches;
  std::mt19937_64 rng;
  int game = -1;      // Global game index.
  int pairing = 0;
  int side = 0;  // Which player is to move.
  int symmetry = 0;
  bool a_is_black = true, in_game = false, retired = false;

  int side_for(go::Color c) const { return (c == go::kBlack) == a_is_black ? 0 : 1; }
};

class MatchRunner {
 public:
  // Player A's games use network a, B's network b (the same object in a round, whose positions then share batches).
  MatchRunner(const nn::Weights& a, const nn::Weights& b, const std::vector<Pairing>& pairings, const MatchConfig& cfg)
      : a_(a),
        b_(b),
        shared_(&a == &b),
        pairings_(pairings),
        cfg_(cfg),
        n_(cfg.board_size),
        max_moves_(cfg.max_moves_per_point * cfg.board_size * cfg.board_size) {
    int total = 0;
    for (const Pairing& p : pairings_) {
      offsets_.push_back(total);
      total += 2 * p.pairs;
    }
    offsets_.push_back(total);
    total_games_ = total;
    margins_.assign(total, 0);
    results_.assign(total, 0);
    moves_.assign(total, 0);
    capped_.assign(total, 0);
    done_.assign(total, 0);
  }

  std::vector<MatchResult> run() {
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    for (int i = 0; i < cfg_.workers; ++i) threads.emplace_back([this, i] { worker(i); });
    for (auto& t : threads) t.join();
    if (error_) std::rethrow_exception(error_);

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::vector<MatchResult> out;
    for (size_t p = 0; p < pairings_.size(); ++p) {
      out.push_back(summarize(offsets_[p], offsets_[p + 1] - offsets_[p]));
      out.back().seconds = seconds;
    }
    return out;
  }

 private:
  // The result of games first .. first + games - 1 (an even number, color-swapped pairs), which must all be over.
  MatchResult summarize(int first, int games) const {
    const int pairs = games / 2;
    MatchResult r;
    r.games = games;
    if (games == 0) return r;
    double sum = 0, total_moves = 0;
    for (int g = first; g < first + games; ++g) {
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
      const int g = first + 2 * p;
      const double pair = (margins_[g] + margins_[g + 1]) / 2.0;
      squares += (pair - r.mean_margin_a) * (pair - r.mean_margin_a);
      const double wins = 0.5 + (results_[g] + results_[g + 1]) / 4.0;
      win_squares += (wins - r.win_rate_a) * (wins - r.win_rate_a);
    }
    if (pairs > 1) {
      r.standard_error = std::sqrt(squares / (pairs - 1) / pairs);
      r.win_rate_error = std::sqrt(win_squares / (pairs - 1) / pairs);
    }
    return r;
  }

  // Marks a game as over. The lock also makes its result visible to the thread that prints.
  // Progress is printed for a single pairing only.
  void report_progress(int game) {
    std::lock_guard<std::mutex> lock(progress_mutex_);
    done_[game] = 1;
    while (finished_prefix_ < total_games_ && done_[finished_prefix_]) {
      ++finished_prefix_;
      if (finished_prefix_ % cfg_.progress != 0 || finished_prefix_ == total_games_) continue;
      const MatchResult r = summarize(0, finished_prefix_);
      std::printf("after %d of %d games: A vs B %+.2f +/- %.2f points per game, W-L-D %d-%d-%d\n", r.games,
                  total_games_, r.mean_margin_a, r.standard_error, r.wins_a, r.wins_b, r.draws);
      std::fflush(stdout);
    }
  }

  void note_finished() {
    std::lock_guard<std::mutex> lock(progress_mutex_);
    ++finished_;
    if (std::FILE* f = std::fopen(cfg_.progress_file.c_str(), "a")) {
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
      std::fprintf(f, "%d/%d %.0f\n", finished_, total_games_, seconds);
      std::fclose(f);
    }
  }

  void worker(int index) {
    try {
      // In a round both players use one network, so one net holds all the worker's positions (one per slot).
      nn::CudaNet net_a(a_, n_, cfg_.batch);
      std::unique_ptr<nn::CudaNet> own_b;
      if (!shared_) own_b = std::make_unique<nn::CudaNet>(b_, n_, cfg_.batch);
      const std::array<nn::CudaNet*, 2> nets = {&net_a, shared_ ? &net_a : own_b.get()};
      const nn::Symmetries symmetries(n_);
      std::vector<std::unique_ptr<Slot>> slots;
      for (int i = 0; i < cfg_.batch; ++i) {
        const uint64_t seed = cfg_.seed * 1000003ULL + static_cast<uint64_t>(index) * 65537ULL + i;
        slots.push_back(std::make_unique<Slot>(seed));
      }

      // pending[k]: the slots whose position goes to nets[k] (all to 0 when shared).
      std::array<std::vector<Slot*>, 2> pending;
      while (!stop_.load(std::memory_order_relaxed)) {
        pending[0].clear();
        pending[1].clear();
        for (auto& slot : slots) {
          if (!prepare(*slot)) continue;
          const int k = shared_ ? 0 : slot->side;
          auto& list = pending[k];
          const int b = static_cast<int>(list.size());
          slot->symmetry = static_cast<int>(slot->rng() % nn::kNumSymmetries);
          const search::Search& s = *slot->searches[slot->side];
          nn::encode_raw(s.leaf_game(), s.leaf_superko(), symmetries.get(slot->symmetry), nets[k]->spatial(b),
                         nets[k]->global(b), nets[k]->ladder_inputs());
          if (cfg_.win_weight > 0) {
            nets[k]->set_komi(b, static_cast<float>(s.utility().komi_for(s.leaf_game().to_move())));
          }
          list.push_back(slot.get());
        }
        if (pending[0].empty() && pending[1].empty()) break;
        for (int k = 0; k < 2; ++k) {
          const int batch = static_cast<int>(pending[k].size());
          if (batch == 0) continue;
          nets[k]->forward(batch);
          for (int b = 0; b < batch; ++b) {
            Slot* slot = pending[k][b];
            slot->searches[slot->side]->apply_evaluation(nets[k]->policy(b), symmetries.get(slot->symmetry),
                                                         nets[k]->score(b),
                                                         cfg_.win_weight > 0 ? nets[k]->win(b) : 0.0f);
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
      if (s.searches[s.side]->next_leaf()) return true;
      finish_move(s);
    }
    return false;
  }

  bool start_game(Slot& s) {
    const int game = next_game_.fetch_add(1);
    if (game >= total_games_) return false;
    const int p = static_cast<int>(std::upper_bound(offsets_.begin(), offsets_.end(), game) - offsets_.begin()) - 1;
    const Pairing& pairing = pairings_[p];
    const int local = game - offsets_[p];
    s.game = game;
    s.pairing = p;
    s.a_is_black = local % 2 == 0;
    const uint64_t seed = s.rng();
    s.searches[0] = std::make_unique<search::Search>(pairing.a, n_, seed);
    s.searches[1] = std::make_unique<search::Search>(pairing.b, n_, seed ^ 0x5555ULL);
    s.searches[0]->set_utility({cfg_.win_weight, a_.win_scale(), cfg_.komi});
    s.searches[1]->set_utility({cfg_.win_weight, b_.win_scale(), cfg_.komi});

    // Both games of a pair share a seed, so they start from the same opening.
    std::mt19937_64 opening_rng(pairing.seed * 7919ULL + static_cast<uint64_t>(local / 2));
    go::Game position(n_, 0.0);
    std::vector<go::Point> legal;
    go::PointMask superko;
    const auto is_low = [this](go::Point q) {
      const int x = q % go::kStride - 1, y = q / go::kStride - 1;
      return std::min({x, y, n_ - 1 - x, n_ - 1 - y}) < 2;  // First or second line.
    };
    for (int i = 0; i < cfg_.opening_moves; ++i) {
      position.classify_moves(legal, superko);
      if (cfg_.high_openings) legal.erase(std::remove_if(legal.begin(), legal.end(), is_low), legal.end());
      if (legal.empty()) break;
      position.play(legal[opening_rng() % legal.size()]);
    }
    s.searches[0]->set_root(position);
    s.searches[1]->set_root(position);
    s.in_game = true;
    begin_search(s);
    return true;
  }

  void begin_search(Slot& s) {
    const Pairing& pairing = pairings_[s.pairing];
    s.side = s.side_for(s.searches[0]->root_game().to_move());
    const int a_visits = pairing.visits > 0 ? pairing.visits : cfg_.visits;
    const int visits = s.side == 1 && pairing.visits_b > 0 ? pairing.visits_b : a_visits;
    s.searches[s.side]->begin(visits, false);
  }

  void finish_move(Slot& s) {
    const go::Point move = s.searches[s.side]->choose_move(0.0);
    s.searches[0]->advance(move);
    s.searches[1]->advance(move);
    const go::Game& game = s.searches[0]->root_game();
    if (game.is_over() || game.move_count() >= max_moves_) {
      const int black = game.board().area_score();
      margins_[s.game] = s.a_is_black ? black : -black;
      const double after_komi = s.a_is_black ? black - cfg_.komi : cfg_.komi - black;
      results_[s.game] = after_komi > 0 ? 1 : after_komi < 0 ? -1 : 0;
      moves_[s.game] = game.move_count();
      capped_[s.game] = game.is_over() ? 0 : 1;
      if (cfg_.progress > 0 && pairings_.size() == 1) report_progress(s.game);
      if (!cfg_.progress_file.empty()) note_finished();
      s.in_game = false;
      s.searches[0].reset();  // Free the trees between games.
      s.searches[1].reset();
    } else {
      begin_search(s);
    }
  }

  const nn::Weights& a_;
  const nn::Weights& b_;
  const bool shared_;
  const std::vector<Pairing> pairings_;
  const MatchConfig& cfg_;
  const int n_, max_moves_;
  int total_games_ = 0;
  std::vector<int> offsets_;  // First global game of each pairing, then the total.
  // Each game index is written by exactly one thread.
  std::vector<int> margins_, results_, moves_, capped_;  // results_: 1, 0 or -1 for A.
  std::mutex progress_mutex_;  // Guards done_ and finished_prefix_.
  std::vector<char> done_;
  int finished_prefix_ = 0;  // Games 0 to finished_prefix_ - 1 are all over.
  int finished_ = 0;  // Games over, for progress_file.
  const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  std::atomic<int> next_game_{0};
  std::atomic<bool> stop_{false};
  std::mutex error_mutex_;
  std::exception_ptr error_;
};

}  // namespace

MatchResult play_match(const nn::Weights& a, const nn::Weights& b, const MatchConfig& cfg) {
  Pairing p;
  p.a = cfg.search;
  p.b = cfg.search_b;
  p.pairs = cfg.pairs;
  p.seed = cfg.seed;
  p.visits = cfg.visits;
  p.visits_b = cfg.visits_b;
  MatchRunner runner(a, b, {p}, cfg);
  return runner.run().front();
}

std::vector<MatchResult> play_round(const nn::Weights& weights, const std::vector<Pairing>& pairings,
                                    const MatchConfig& cfg) {
  MatchRunner runner(weights, weights, pairings, cfg);
  return runner.run();
}

}  // namespace selfplay
