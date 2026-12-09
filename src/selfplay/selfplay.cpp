#include "selfplay/selfplay.h"

#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "go/board.h"
#include "nn/cuda_net.h"
#include "nn/features.h"

namespace selfplay {
namespace {

// Record layout, little-endian and packed. Must match python/gonet/data.py.
//   0 u32 game_id       4 u16 move_number   6 u16 root_visits
//   8 u8  prev_pass     9 u8  has_policy   10 u8  capped   11 u8 to_move (1 Black, 2 White; 0 in older files)
//  12 f32 search_score (mover's side)
//  16 i16 raw[4][n*n]
//     u16 visits[n*n+1], pass last
//     i8  ownership[n*n] (+1 mover, -1 opponent, 0 neutral)
constexpr size_t kHeaderBytes = 16;
constexpr size_t kCappedOffset = 10;

size_t record_bytes(int n) {
  const size_t area = static_cast<size_t>(n) * n;
  return kHeaderBytes + nn::kDataPlanes * area * sizeof(int16_t) + (area + 1) * sizeof(uint16_t) +
         area;
}

struct StartPosition {
  std::vector<int8_t> stones;  // 0 empty, 1 the player to move, 2 the opponent.
  bool prev_pass = false;
};

std::vector<StartPosition> load_start_positions(const std::string& path, int n) {
  std::vector<StartPosition> out;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::string board;
  int prev_pass = 0;
  while (in >> board >> prev_pass) {
    if (static_cast<int>(board.size()) != n * n) throw std::runtime_error("bad start position in " + path);
    StartPosition p;
    p.prev_pass = prev_pass != 0;
    for (char c : board) p.stones.push_back(static_cast<int8_t>(c == 'X' ? 1 : c == 'O' ? 2 : 0));
    out.push_back(std::move(p));
  }
  return out;
}

// The player to move becomes Black. False if the stones do not form a legal position.
bool build_start(const StartPosition& p, int n, go::Game& game) {
  for (int i = 0; i < n * n; ++i) {
    if (!p.stones[i]) continue;
    game.set_to_move(p.stones[i] == 1 ? go::kBlack : go::kWhite);
    if (!game.play(go::make_point(i % n, i / n))) return false;
  }
  if (p.prev_pass) {
    game.set_to_move(go::kWhite);
    if (!game.play(go::kPass)) return false;
  }
  game.set_to_move(go::kBlack);
  return true;
}

// A single-point eye that the opponent cannot falsify. Used only for statistics.
bool is_true_eye(const go::Board& b, go::Point p, go::Color c) {
  for (int d : {-go::kStride, -1, 1, go::kStride}) {
    const go::Color q = b.color(static_cast<go::Point>(p + d));
    if (q != c && q != go::kBorder) return false;
  }
  int opponent = 0, border = 0;
  for (int d : {-go::kStride - 1, -go::kStride + 1, go::kStride - 1, go::kStride + 1}) {
    const go::Color q = b.color(static_cast<go::Point>(p + d));
    opponent += q == go::opposite(c);
    border += q == go::kBorder;
  }
  return opponent <= (border > 0 ? 0 : 1);
}

class DataWriter {
 public:
  DataWriter(const Config& cfg)
      : dir_(cfg.out_dir), n_(cfg.board_size), seed_(cfg.seed), limit_(cfg.positions_per_file) {
    std::filesystem::create_directories(dir_);
  }

  void add(const std::vector<uint8_t>& records, int count) {
    std::vector<uint8_t> full;
    int full_count = 0, file = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      buffer_.insert(buffer_.end(), records.begin(), records.end());
      count_ += count;
      if (count_ < limit_) return;
      full.swap(buffer_);
      full_count = std::exchange(count_, 0);
      file = next_file_++;
    }
    write_file(full, full_count, file);  // Compress outside the lock.
  }

  void flush() {
    std::vector<uint8_t> rest;
    int rest_count = 0, file = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (count_ == 0) return;
      rest.swap(buffer_);
      rest_count = std::exchange(count_, 0);
      file = next_file_++;
    }
    write_file(rest, rest_count, file);
  }

 private:
  void write_file(const std::vector<uint8_t>& data, int count, int file) const {
    std::vector<char> packed(ZSTD_compressBound(data.size()));
    const size_t size = ZSTD_compress(packed.data(), packed.size(), data.data(), data.size(), 3);
    if (ZSTD_isError(size)) throw std::runtime_error(ZSTD_getErrorName(size));

    char name[64];
    std::snprintf(name, sizeof name, "selfplay-%llu-%05d.gosp",
                  static_cast<unsigned long long>(seed_), file);
    const std::filesystem::path path = std::filesystem::path(dir_) / name;
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
      std::ofstream out(tmp, std::ios::binary);
      const uint32_t header[4] = {0x50534F47 /* "GOSP" */, 1, static_cast<uint32_t>(n_),
                                  static_cast<uint32_t>(count)};
      const uint64_t raw_size = data.size();
      out.write(reinterpret_cast<const char*>(header), sizeof header);
      out.write(reinterpret_cast<const char*>(&raw_size), sizeof raw_size);
      out.write(packed.data(), static_cast<std::streamsize>(size));
      out.close();
      if (!out) throw std::runtime_error("failed to write " + tmp.string());
    }
    // The rename means a reader never sees a partial file.
    std::filesystem::rename(tmp, path);
  }

  std::string dir_;
  int n_;
  uint64_t seed_;
  int limit_;
  std::mutex mutex_;
  std::vector<uint8_t> buffer_;
  int count_ = 0, next_file_ = 0;
};

struct Slot {
  Slot(const search::Params& params, int n, uint64_t seed)
      : rng(seed ^ 0x9E3779B97F4A7C15ULL) {
    searches[0] = std::make_unique<search::Search>(params, n, seed);
    searches[1] = std::make_unique<search::Search>(params, n, seed ^ 0x5DEECE66DULL);
  }

  // With two networks (Config weights B), each has its own search; searches[0] is network A's. With one network,
  // only searches[0] plays. a_color: the color network A plays this game.
  std::unique_ptr<search::Search> searches[2];
  go::Color a_color = go::kBlack;
  bool two = false;
  int mover() const { return two && searches[0]->root_game().to_move() != a_color ? 1 : 0; }
  search::Search& search() { return *searches[mover()]; }
  int eval_net = 0;  // The network whose search waits for the current leaf's evaluation.
  std::mt19937_64 rng;
  std::vector<uint8_t> records;
  std::vector<go::Color> movers;
  std::vector<go::Point> legal;
  uint32_t game_id = 0;
  int symmetry = 0;
  int branch_move = 0;  // Moves searched since the start position.
  bool full = false, in_game = false, retired = false, branched = false;
  bool empty_start = false;  // Began from the empty board (empty_fraction): its first moves are sampled.
};

class Runner {
 public:
  Runner(const nn::Weights& weights, const nn::Weights* weights_b, const Config& cfg)
      : weights_(weights),
        weights_b_(weights_b),
        cfg_(cfg),
        n_(cfg.board_size),
        area_(cfg.board_size * cfg.board_size),
        record_bytes_(record_bytes(cfg.board_size)),
        max_moves_(cfg.max_moves_per_point * area_),
        writer_(cfg) {
    if (!cfg.start_positions.empty() && cfg.start_fraction > 0) {
      starts_ = load_start_positions(cfg.start_positions, n_);
    }
  }

  Summary run() {
    const auto start = std::chrono::steady_clock::now();
    running_ = cfg_.workers;
    std::vector<std::thread> threads;
    for (int i = 0; i < cfg_.workers; ++i) threads.emplace_back([this, i] { worker(i); });

    auto seconds = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    double next_report = 10;
    while (running_.load() > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      if (seconds() >= next_report) {
        report(seconds());
        next_report += 10;
      }
    }
    for (auto& t : threads) t.join();
    if (error_) std::rethrow_exception(error_);
    writer_.flush();

    Summary s;
    s.games = games_;
    s.moves = moves_;
    s.positions = positions_;
    s.policy_positions = policy_positions_;
    s.capped = capped_;
    s.evals = evals_;
    s.black_margin_sum = black_margin_sum_;
    s.abs_margin_sum = abs_margin_sum_;
    s.eye_fills = eye_fills_;
    s.atari_eye_fills = atari_eye_fills_;
    s.final_neutral = final_neutral_;
    s.final_atari_stones = final_atari_stones_;
    s.final_boards_with_atari = final_boards_with_atari_;
    s.branched = branched_;
    s.empty_started = empty_started_;
    s.branch_searches = branch_searches_;
    s.a_games = a_games_;
    s.a_margin_sum = a_margin_sum_;
    s.a_margin_sq_sum = a_margin_sq_sum_;
    s.a_black_games = a_black_games_;
    s.seconds = seconds();
    return s;
  }

 private:
  void report(double t) const {
    const long games = games_;
    std::printf("[%6.0fs] games=%ld (%.1f/s) evals/s=%.0f mean moves=%.1f capped=%.1f%%\n", t, games,
                games / t, evals_ / t, games ? static_cast<double>(moves_) / games : 0.0,
                games ? 100.0 * capped_ / games : 0.0);
    std::fflush(stdout);
  }

  void worker(int index) {
    try {
      nn::CudaNet net_a(weights_, n_, cfg_.batch);
      std::unique_ptr<nn::CudaNet> net_b;
      if (weights_b_ != nullptr) net_b = std::make_unique<nn::CudaNet>(*weights_b_, n_, cfg_.batch);
      nn::CudaNet* nets[2] = {&net_a, net_b.get()};
      const nn::Symmetries symmetries(n_);
      std::vector<std::unique_ptr<Slot>> slots;
      for (int i = 0; i < cfg_.batch; ++i) {
        const uint64_t seed = cfg_.seed * 1000003ULL + static_cast<uint64_t>(index) * 65537ULL + i;
        slots.push_back(std::make_unique<Slot>(cfg_.search, n_, seed));
      }

      std::vector<Slot*> active[2];
      while (!stop_.load(std::memory_order_relaxed)) {
        active[0].clear();
        active[1].clear();
        for (auto& slot : slots) {
          if (!prepare(*slot)) continue;
          const int k = slot->mover();
          slot->eval_net = k;
          nn::CudaNet& net = *nets[k];
          const int b = static_cast<int>(active[k].size());
          slot->symmetry = static_cast<int>(slot->rng() % nn::kNumSymmetries);
          nn::encode_raw(slot->search().leaf_game(), slot->search().leaf_superko(),
                         symmetries.get(slot->symmetry), net.spatial(b), net.global(b),
                         net.ladder_inputs());
          active[k].push_back(slot.get());
        }
        if (active[0].empty() && active[1].empty()) break;
        for (int k = 0; k < 2; ++k) {
          const int batch = static_cast<int>(active[k].size());
          if (batch == 0) continue;
          nn::CudaNet& net = *nets[k];
          net.forward(batch);
          for (int b = 0; b < batch; ++b) {
            active[k][b]->searches[k]->apply_evaluation(net.policy(b), symmetries.get(active[k][b]->symmetry),
                                                       net.score(b));
          }
          evals_ += batch;
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex_);
      if (!error_) error_ = std::current_exception();
      stop_ = true;
    }
    --running_;
  }

  // Advances the slot until it has a leaf to evaluate. False once it has no more games.
  bool prepare(Slot& s) {
    while (!s.retired) {
      if (!s.in_game && !start_game(s)) {
        s.retired = true;
        break;
      }
      if (s.search().next_leaf()) return true;
      finish_move(s);
    }
    return false;
  }

  bool start_game(Slot& s) {
    const long id = next_game_.fetch_add(1);
    if (id >= cfg_.games) return false;
    s.game_id = cfg_.game_id_offset + static_cast<uint32_t>(id);
    s.records.clear();
    s.movers.clear();

    go::Game game(n_, 0.0);
    bool branched = false;
    const bool from_start =
        !starts_.empty() &&
        (cfg_.start_first ? id < std::llround(cfg_.start_fraction * static_cast<double>(cfg_.games))
                          : std::uniform_real_distribution<double>(0, 1)(s.rng) < cfg_.start_fraction);
    if (from_start) {
      branched = build_start(starts_[s.rng() % starts_.size()], n_, game);
      if (!branched) game = go::Game(n_, 0.0);
    }
    s.empty_start = false;
    if (branched) {
      ++branched_;
    } else if (cfg_.empty_fraction > 0 &&
               std::uniform_real_distribution<double>(0, 1)(s.rng) < cfg_.empty_fraction) {
      s.empty_start = true;  // The empty board; the opening's variety comes from sampled moves.
      ++empty_started_;
    } else {
      const bool high = cfg_.high_opening_fraction > 0 &&
                        std::uniform_real_distribution<double>(0, 1)(s.rng) < cfg_.high_opening_fraction;
      const auto is_low = [this](go::Point p) {
        const int x = p % go::kStride - 1, y = p / go::kStride - 1;
        return std::min({x, y, n_ - 1 - x, n_ - 1 - y}) < 2;  // First or second line.
      };
      go::PointMask superko;
      for (int i = 0; i < cfg_.opening_moves; ++i) {
        game.classify_moves(s.legal, superko);
        if (high) s.legal.erase(std::remove_if(s.legal.begin(), s.legal.end(), is_low), s.legal.end());
        if (s.legal.empty()) break;
        game.play(s.legal[s.rng() % s.legal.size()]);
      }
    }
    s.branched = branched;
    s.branch_move = 0;
    s.two = weights_b_ != nullptr;
    s.a_color = id % 2 == 0 ? go::kBlack : go::kWhite;  // Network A plays Black in even games.
    s.searches[0]->set_root(game);
    if (s.two) s.searches[1]->set_root(game);
    s.in_game = true;
    start_search(s);
    return true;
  }

  void start_search(Slot& s) {
    if (s.branched) {
      const int k = s.branch_move++;
      const int deep = cfg_.branch_deep_moves, mid = deep + cfg_.branch_mid_moves,
                tail = mid + cfg_.branch_tail_moves;
      if (k < tail) {
        s.full = true;
        ++branch_searches_;
        s.search().begin(k < deep ? cfg_.branch_deep_visits : k < mid ? cfg_.branch_mid_visits : cfg_.full_visits,
                       true);
        return;
      }
    }
    s.full = std::uniform_real_distribution<double>(0, 1)(s.rng) < cfg_.full_prob;
    s.search().begin(s.full ? cfg_.full_visits : cfg_.cheap_visits, s.full);
  }

  void append_record(Slot& s) {
    const go::Game& game = s.search().root_game();
    const size_t offset = s.records.size();
    s.records.resize(offset + record_bytes_, 0);
    uint8_t* r = s.records.data() + offset;

    const uint16_t move_number = static_cast<uint16_t>(game.move_count());
    const uint16_t root_visits = static_cast<uint16_t>(std::min(s.search().root_visits(), 65535));
    const float value = static_cast<float>(s.search().root_value());
    std::memcpy(r, &s.game_id, 4);
    std::memcpy(r + 4, &move_number, 2);
    std::memcpy(r + 6, &root_visits, 2);
    r[8] = game.previous_was_pass() ? 1 : 0;
    r[9] = s.full ? 1 : 0;
    r[11] = game.to_move() == go::kBlack ? 1 : 2;
    std::memcpy(r + 12, &value, 4);

    std::vector<int16_t>& raw = raw_scratch();
    std::vector<uint16_t>& visits = visits_scratch();
    raw.resize(nn::kDataPlanes * area_);
    visits.resize(area_ + 1);
    float global[nn::kNumGlobal];
    nn::encode_data(game, raw.data(), global);
    s.search().root_visit_counts(visits.data(), /*prune=*/true);  // Raw counts unless forcing.
    std::memcpy(r + kHeaderBytes, raw.data(), raw.size() * sizeof(int16_t));
    std::memcpy(r + kHeaderBytes + raw.size() * sizeof(int16_t), visits.data(),
                visits.size() * sizeof(uint16_t));
    s.movers.push_back(game.to_move());
    if (s.full) ++policy_positions_;
  }

  void finish_move(Slot& s) {
    append_record(s);
    search::Search& mover = s.search();
    const bool sampled = s.empty_start && mover.root_game().move_count() < cfg_.temperature_moves;
    const go::Point move = mover.choose_move(sampled ? cfg_.opening_temperature : cfg_.temperature);
    const go::Game& before = mover.root_game();
    const bool eye_fill =
        move != go::kPass && is_true_eye(before.board(), move, before.to_move());
    s.searches[0]->advance(move);  // Both searches follow the game; the idle one keeps what it had searched.
    if (s.two) s.searches[1]->advance(move);
    const go::Game& game = s.searches[0]->root_game();
    if (eye_fill) {
      ++eye_fills_;
      if (game.board().liberties(move) == 1) ++atari_eye_fills_;
    }
    if (game.is_over() || game.move_count() >= max_moves_) {
      finish_game(s);
    } else {
      start_search(s);
    }
  }

  void finish_game(Slot& s) {
    const go::Game& game = s.searches[0]->root_game();
    std::array<int8_t, go::kNumPoints> owner;
    const int margin = game.board().area_score(&owner);
    const bool capped = !game.is_over();
    if (!capped) {
      int neutral = 0, atari = 0;
      for (int y = 0; y < n_; ++y) {
        for (int x = 0; x < n_; ++x) {
          const go::Point p = go::make_point(x, y);
          neutral += owner[p] == 0;
          atari += game.board().color(p) != go::kEmpty && game.board().liberties(p) == 1;
        }
      }
      final_neutral_ += neutral;
      final_atari_stones_ += atari;
      final_boards_with_atari_ += atari > 0;
    }

    const size_t owner_offset = record_bytes_ - area_;
    for (size_t j = 0; j < s.movers.size(); ++j) {
      uint8_t* r = s.records.data() + j * record_bytes_;
      r[kCappedOffset] = capped ? 1 : 0;
      const int sign = s.movers[j] == go::kBlack ? 1 : -1;
      for (int y = 0, i = 0; y < n_; ++y) {
        for (int x = 0; x < n_; ++x, ++i) {
          const int8_t own = static_cast<int8_t>(owner[go::make_point(x, y)] * sign);
          std::memcpy(r + owner_offset + i, &own, 1);
        }
      }
    }
    const int count = static_cast<int>(s.movers.size());
    if (count > 0) writer_.add(s.records, count);

    positions_ += count;
    moves_ += game.move_count();
    capped_ += capped;
    black_margin_sum_ += margin;
    abs_margin_sum_ += std::abs(margin);
    if (s.two && !capped) {
      // Network A's result: margin from A's side (no komi: the score objective's margin, as the gates use).
      const long a = s.a_color == go::kBlack ? margin : -margin;
      std::lock_guard<std::mutex> lock(a_mutex_);
      ++a_games_;
      a_margin_sum_ += a;
      a_margin_sq_sum_ += a * a;
      a_black_games_ += s.a_color == go::kBlack;
    }
    ++games_;
    s.in_game = false;
  }

  static std::vector<int16_t>& raw_scratch() {
    thread_local std::vector<int16_t> v;
    return v;
  }
  static std::vector<uint16_t>& visits_scratch() {
    thread_local std::vector<uint16_t> v;
    return v;
  }

  const nn::Weights& weights_;
  const nn::Weights* weights_b_;  // Network B, or null for self-play of one network.
  const Config& cfg_;
  std::mutex a_mutex_;
  long a_games_ = 0, a_margin_sum_ = 0, a_margin_sq_sum_ = 0, a_black_games_ = 0;
  const int n_, area_;
  const size_t record_bytes_;
  const int max_moves_;
  DataWriter writer_;

  std::atomic<long> next_game_{0}, games_{0}, moves_{0}, positions_{0}, policy_positions_{0};
  std::atomic<long> capped_{0}, evals_{0}, black_margin_sum_{0}, abs_margin_sum_{0};
  std::atomic<long> eye_fills_{0}, atari_eye_fills_{0}, final_neutral_{0};
  std::atomic<long> final_atari_stones_{0}, final_boards_with_atari_{0}, branched_{0}, branch_searches_{0};
  std::atomic<long> empty_started_{0};
  std::vector<StartPosition> starts_;
  std::atomic<int> running_{0};
  std::atomic<bool> stop_{false};
  std::mutex error_mutex_;
  std::exception_ptr error_;
};

}  // namespace

Summary run(const nn::Weights& weights, const Config& cfg, const nn::Weights* weights_b) {
  Runner runner(weights, weights_b, cfg);
  return runner.run();
}

}  // namespace selfplay
