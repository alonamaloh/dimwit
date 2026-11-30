// Tests the concurrent search against the sequential reference with a fake network.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "go/board.h"
#include "nn/features.h"
#include "search/mcts.h"
#include "search/parallel.h"

using namespace go;
using search::InferenceBackend;
using search::InferenceLane;
using search::ParallelConfig;
using search::ParallelSearch;
using search::Params;
using search::Search;
using search::SearchLimits;

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

#ifndef TIME_SLACK
#define TIME_SLACK 0.05  // Sanitizer builds override this.
#endif

namespace {

// A win prediction that depends on the position (through the score) and on komi.
float fake_win(float score, float komi_for_mover) { return std::tanh((score - komi_for_mover) / 3.0f); }

// A deterministic function of the encoded position, with no exact ties.
void fake_eval(const int16_t* raw, const float* global, int n, float* policy, float& score) {
  const int area = n * n;
  uint64_t h = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(global[0]);
  int material = 0;
  for (int i = 0; i < nn::kRawPlanes * area; ++i) {
    h = (h ^ static_cast<uint16_t>(raw[i])) * 0x100000001b3ULL;
    if (i < area) material += raw[i] == 1 ? 1 : raw[i] == 2 ? -1 : 0;
  }
  std::mt19937_64 gen(h);
  // The index term keeps priors distinct, because the two searches break exact ties differently.
  for (int i = 0; i <= area; ++i) {
    policy[i] = static_cast<float>(gen() % 1000) / 250.0f + static_cast<float>(i) / 1024.0f;
  }
  score = static_cast<float>(material) + static_cast<float>(gen() % 100000) / 25000.0f - 2.0f;
}

class FakeBackend;

class FakeLane final : public InferenceLane {
 public:
  FakeLane(FakeBackend& owner, int n, int batch);
  int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
  float* global(int i) override { return global_.data() + i * nn::kNumGlobal; }
  void forward(int batch) override;
  const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
  float score(int i) const override { return score_[i]; }
  void set_komi(int i, float komi_for_mover) override { komi_[i] = komi_for_mover; }
  float win(int i) const override { return fake_win(score_[i], komi_[i]); }

 private:
  FakeBackend& owner_;
  int n_;
  std::vector<int16_t> raw_;
  std::vector<float> global_, policy_, score_, komi_;
  std::mt19937 rng_{std::random_device{}()};
};

class FakeBackend final : public InferenceBackend {
 public:
  std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
    return std::make_unique<FakeLane>(*this, n, batch);
  }
  std::atomic<long> evaluations{0}, batches{0};
  std::atomic<int> max_batch_seen{0};
  int max_delay_us = 0;
  int fixed_delay_us = 0;
  long fail_after = -1;
};

FakeLane::FakeLane(FakeBackend& owner, int n, int batch)
    : owner_(owner),
      n_(n),
      raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
      global_(static_cast<size_t>(batch) * nn::kNumGlobal),
      policy_(static_cast<size_t>(batch) * (n * n + 1)),
      score_(batch),
      komi_(batch) {}

void FakeLane::forward(int batch) {
  const long done = owner_.evaluations.fetch_add(batch);
  owner_.batches.fetch_add(1);
  int seen = owner_.max_batch_seen.load();
  while (batch > seen && !owner_.max_batch_seen.compare_exchange_weak(seen, batch)) {}
  if (owner_.fail_after >= 0 && done >= owner_.fail_after) throw std::runtime_error("fake GPU failure");
  if (owner_.fixed_delay_us > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(owner_.fixed_delay_us));
  }
  if (owner_.max_delay_us > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(rng_() % (owner_.max_delay_us + 1)));
  }
  for (int i = 0; i < batch; ++i) {
    fake_eval(spatial(i), global(i), n_, policy_.data() + i * (n_ * n_ + 1), score_[i]);
  }
}

ParallelConfig sequential_config() {
  ParallelConfig c;
  c.threads = 1;
  c.inflight = 1;
  c.batch = 1;
  c.lanes = 1;
  c.batch_wait_ms = 0;
  c.random_symmetry = false;
  c.early_stop = false;
  return c;
}

void run_reference(Search& s, int n, int visits) {
  std::vector<int16_t> raw(nn::kRawPlanes * n * n);
  std::vector<float> policy(n * n + 1);
  float global[nn::kNumGlobal];
  s.begin(visits, false);
  while (s.next_leaf()) {
    float score = 0;
    nn::encode_raw(s.leaf_game(), s.leaf_superko(), nullptr, raw.data(), global);
    fake_eval(raw.data(), global, n, policy.data(), score);
    const float komi = static_cast<float>(s.utility().komi_for(s.leaf_game().to_move()));
    s.apply_evaluation(policy.data(), nullptr, score, fake_win(score, komi));
  }
}

void test_matches_sequential_reference(const search::Utility& utility) {
  long compared = 0;
  std::mt19937_64 rng(17);
  for (int n : {2, 3, 5, 7, 9}) {
    for (int game = 0; game < (n <= 5 ? 12 : 4); ++game) {
      FakeBackend backend;
      ParallelSearch parallel(Params{}, sequential_config(), n, backend);
      Search reference(Params{}, n, 3);
      parallel.set_utility(utility);
      reference.set_utility(utility);
      const Game start(n, 0.0);
      parallel.set_root(start);
      reference.set_root(start);
      for (int ply = 0; ply < 3 * n * n && !reference.root_game().is_over(); ++ply) {
        const int visits = 2 + static_cast<int>(rng() % 150);
        run_reference(reference, n, visits);
        parallel.run(SearchLimits{visits});
        CHECK(parallel.validate());
        CHECK(reference.validate());
        CHECK(parallel.root_visits() == reference.root_visits());
        CHECK(std::abs(parallel.root_value() - reference.root_value()) < 1e-6);

        std::vector<uint16_t> ref_counts(n * n + 1);
        std::vector<uint32_t> par_counts(n * n + 1);
        reference.root_visit_counts(ref_counts.data());
        parallel.root_visit_counts(par_counts.data());
        for (int i = 0; i <= n * n; ++i) CHECK(par_counts[i] == ref_counts[i]);
        ++compared;

        const Point move = reference.choose_move(0.0);
        reference.advance(move);
        parallel.advance(move);
      }
    }
  }
  std::printf("sequential reference, K=%g komi %g: identical visit counts over %ld searches\n",
              utility.win_weight, utility.komi, compared);
}

void test_concurrency_invariants() {
  struct Case {
    int threads, inflight, batch, lanes, delay;
  };
  const Case cases[] = {{2, 2, 1, 1, 0},    {4, 8, 4, 2, 50},    {8, 32, 16, 2, 100},
                        {8, 128, 64, 2, 0}, {12, 256, 32, 3, 200}, {16, 16, 8, 2, 20},
                        {3, 64, 64, 1, 300}};
  std::mt19937_64 rng(23);
  long searches = 0;
  for (const Case& c : cases) {
    for (int n : {2, 3, 5, 9}) {
      FakeBackend backend;
      backend.max_delay_us = c.delay;
      ParallelConfig cfg;
      cfg.threads = c.threads;
      cfg.inflight = c.inflight;
      cfg.batch = c.batch;
      cfg.lanes = c.lanes;
      cfg.early_stop = false;
      cfg.seed = rng();
      ParallelSearch s(Params{}, cfg, n, backend);
      s.set_root(Game(n, 0.0));
      for (int ply = 0; ply < 2 * n * n && !s.root_game().is_over(); ++ply) {
        const int target = 2 + static_cast<int>(rng() % 400);
        const int before = s.root_visits();
        s.run(SearchLimits{target});
        CHECK(s.root_visits() == std::max({target, before, 2}));
        CHECK(s.validate());
        std::vector<uint32_t> counts(n * n + 1);
        s.root_visit_counts(counts.data());
        long sum = 0;
        for (uint32_t v : counts) sum += v;
        CHECK(sum == s.root_visits() - 1);
        const Point move = s.choose_move();
        const int reused = static_cast<int>(counts[point_index(move, n)]);
        CHECK(reused > 0);
        s.advance(move);
        CHECK(s.root_visits() == reused);
        if (!s.root_game().is_over()) CHECK(s.validate());
        ++searches;
      }
    }
  }
  std::printf("concurrency invariants: ok over %ld searches\n", searches);
}

void test_batches_form() {
  FakeBackend backend;
  backend.fixed_delay_us = 300;
  ParallelConfig cfg;
  cfg.threads = 8;
  cfg.inflight = 128;
  cfg.batch = 64;
  cfg.lanes = 2;
  cfg.early_stop = false;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));
  s.run(SearchLimits{4000});
  CHECK(s.root_visits() == 4000);
  CHECK(s.validate());
  const double mean = static_cast<double>(s.last_stats().evaluations) / s.last_stats().batches;
  std::printf("batching: %ld evaluations in %ld batches, mean batch %.1f, largest %d\n",
              s.last_stats().evaluations, s.last_stats().batches, mean, backend.max_batch_seen.load());
  CHECK(mean > 8);
}

void test_time_limit() {
  FakeBackend backend;
  backend.fixed_delay_us = 500;
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  cfg.early_stop = false;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));
  auto started = std::chrono::steady_clock::now();
  s.run(SearchLimits{100000000, 0.25});
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::printf("time limit: asked for 0.25s, used %.3fs, %d visits\n", seconds, s.root_visits());
  CHECK(seconds >= 0.25 && seconds < 0.25 + TIME_SLACK);
  CHECK(s.root_visits() > 100);
  CHECK(s.validate());

  // An expired clock still produces a searched move.
  s.set_root(Game(9, 0.0));
  s.run(SearchLimits{100000000, 0.0});
  CHECK(s.root_visits() >= 2);
  CHECK(s.validate());
  CHECK(s.choose_move() != kPass || s.root_visits() >= 2);
}

void test_tree_memory_limit() {
  FakeBackend backend;
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  cfg.early_stop = false;
  cfg.max_tree_bytes = uint64_t{4} << 20;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));

  // With no other limit, only the memory guard can end this search.
  s.run(SearchLimits{SearchLimits::kNoVisitLimit});
  CHECK(s.last_stats().tree_full);
  CHECK(s.root_visits() > 1000);
  CHECK(s.tree_bytes() <= cfg.max_tree_bytes);
  CHECK(s.validate());

  // Reusing the subtree frees room, so the next search can continue.
  s.advance(s.choose_move());
  const int kept = s.root_visits();
  CHECK(s.tree_bytes() < cfg.max_tree_bytes);
  s.run(SearchLimits{SearchLimits::kNoVisitLimit});
  CHECK(s.last_stats().tree_full);
  CHECK(s.root_visits() > kept);
  CHECK(s.tree_bytes() <= cfg.max_tree_bytes);
  CHECK(s.validate());

  // A tree that is already full still answers at once with a legal move.
  const int before = s.root_visits();
  s.run(SearchLimits{SearchLimits::kNoVisitLimit});
  CHECK(s.root_visits() == before);
  CHECK(s.last_stats().tree_full);
  CHECK(s.root_game().is_legal(s.choose_move()));
}

void test_tree_memory_is_recycled() {
  for (int n : {9, 19}) {
    FakeBackend backend;
    ParallelConfig cfg;
    cfg.threads = 4;
    cfg.inflight = 16;
    cfg.batch = 8;
    cfg.early_stop = false;
    cfg.max_tree_bytes = uint64_t{48} << 20;
    ParallelSearch s(Params{}, cfg, n, backend);
    s.set_root(Game(n, 0.0));
    uint64_t largest_kept = 0;
    for (int move = 0; move < 5; ++move) {
      s.run(SearchLimits{SearchLimits::kNoVisitLimit});
      CHECK(s.last_stats().tree_full);
      CHECK(s.tree_bytes() <= cfg.max_tree_bytes);
      s.advance(s.choose_move());
      largest_kept = std::max(largest_kept, s.tree_bytes());
      // Chunks are allocated whole: allow one partly used chunk per pool.
      const uint64_t slack = 2 * (uint64_t{1} << 16) * (40 + 12);
      CHECK(s.reserved_bytes() <= cfg.max_tree_bytes + largest_kept + slack);
    }
    CHECK(s.validate());
  }
}

void test_forced_move_uses_no_clock() {
  FakeBackend backend;
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  ParallelSearch s(Params{}, cfg, 3, backend);
  // White owns the board except two eyes, so Black's only legal move is to pass.
  Game g(3, 0.0);
  for (auto [x, y] : {std::pair{1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}, {0, 2}, {1, 2}}) {
    CHECK(g.play(kPass));
    CHECK(g.play(make_point(x, y)));
  }
  CHECK(g.to_move() == go::kBlack && !g.is_legal(make_point(0, 0)) && !g.is_legal(make_point(2, 2)));
  s.set_root(g);
  const auto started = std::chrono::steady_clock::now();
  s.run(SearchLimits{SearchLimits::kNoVisitLimit, 5.0});
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::printf("forced move: %.3fs of a 5s budget\n", seconds);
  CHECK(seconds < 1.0);
  CHECK(s.last_stats().early_stopped);
  CHECK(s.choose_move() == kPass);
  CHECK(s.validate());
}

void test_unsettled_extension() {
  // Every position strongly prefers point A, then B. Owning the valued point is worth a
  // little, so the most-visited move A has the best mean only when A is the valued point.
  class TwoPointLane final : public InferenceLane {
   public:
    TwoPointLane(int n, int batch, int a, int b, int valued)
        : n_(n), a_(a), b_(b), valued_(valued),
          raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
          global_(static_cast<size_t>(batch) * nn::kNumGlobal),
          policy_(static_cast<size_t>(batch) * (n * n + 1)), score_(batch) {}
    int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
    float* global(int i) override { return global_.data() + i * nn::kNumGlobal; }
    void forward(int batch) override {
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      for (int i = 0; i < batch; ++i) {
        float* out = policy_.data() + i * (n_ * n_ + 1);
        std::fill(out, out + n_ * n_ + 1, -10.0f);
        out[a_] = 6.0f;
        out[b_] = 3.0f;
        const int stone = spatial(i)[valued_];
        score_[i] = stone == 1 ? 0.001f : stone == 2 ? -0.001f : 0.0f;
      }
    }
    const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
    float score(int i) const override { return score_[i]; }

   private:
    int n_, a_, b_, valued_;
    std::vector<int16_t> raw_;
    std::vector<float> global_, policy_, score_;
  };
  class TwoPointBackend final : public InferenceBackend {
   public:
    TwoPointBackend(int a, int b, int valued) : a_(a), b_(b), valued_(valued) {}
    std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
      return std::make_unique<TwoPointLane>(n, batch, a_, b_, valued_);
    }

   private:
    int a_, b_, valued_;
  };

  const Point a = make_point(4, 4), b = make_point(2, 2);
  const int ia = point_index(a, 9), ib = point_index(b, 9);
  struct Outcome {
    double seconds;
    bool extended, early_stopped;
    Point move;
  };
  const auto search = [&](int valued, bool early_stop, double base, double extended) {
    TwoPointBackend backend(ia, ib, valued);
    ParallelConfig cfg;
    cfg.threads = 4;
    cfg.inflight = 16;
    cfg.batch = 8;
    cfg.random_symmetry = false;
    cfg.early_stop = early_stop;
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_root(Game(9, 0.0));
    const auto started = std::chrono::steady_clock::now();
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, base, extended});
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    CHECK(s.validate());
    return Outcome{seconds, s.last_stats().extended, s.last_stats().early_stopped, s.choose_move()};
  };

  // While a less-visited move has the better mean, the search uses the longer limit.
  const Outcome unsettled = search(ib, false, 0.10, 0.30);
  std::printf("unsettled: limits 0.10s and 0.30s, used %.3fs\n", unsettled.seconds);
  CHECK(unsettled.move == a && unsettled.extended);
  CHECK(unsettled.seconds >= 0.30 && unsettled.seconds < 0.30 + TIME_SLACK);

  // When the most-visited move also has the best mean, it stops at the normal limit.
  const Outcome settled = search(ia, false, 0.10, 0.30);
  std::printf("settled: limits 0.10s and 0.30s, used %.3fs\n", settled.seconds);
  CHECK(settled.move == a && !settled.extended);
  CHECK(settled.seconds >= 0.10 && settled.seconds < 0.10 + TIME_SLACK);

  // Without a longer limit, an unsettled search still stops on time.
  const Outcome off = search(ib, false, 0.10, 0.0);
  CHECK(!off.extended && off.seconds < 0.10 + TIME_SLACK);

  // Early stopping counts the visits available under the longer limit: the leader is
  // far enough ahead to stop before that limit, but not before the normal one.
  const Outcome stopped = search(ib, true, 0.20, 0.60);
  std::printf("unsettled with early stop: limits 0.20s and 0.60s, used %.3fs\n", stopped.seconds);
  CHECK(stopped.move == a && stopped.extended && stopped.early_stopped);
  CHECK(stopped.seconds > 0.20 && stopped.seconds < 0.60);
}

void test_waking_gpu_does_not_end_the_search() {
  // A GPU that has been idle runs its first batches slowly. The policy puts nearly all
  // visits on one move, so the lead is about the size of the tree, as after tree reuse.
  struct Delays {
    std::atomic<int> slow_batches{0}, slow_us{0}, fast_us{0};
  };
  class WakingLane final : public InferenceLane {
   public:
    WakingLane(Delays& delays, int n, int batch, int a, int b)
        : delays_(delays), n_(n), a_(a), b_(b),
          raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
          global_(static_cast<size_t>(batch) * nn::kNumGlobal),
          policy_(static_cast<size_t>(batch) * (n * n + 1)), score_(batch, 0.0f) {}
    int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
    float* global(int i) override { return global_.data() + i * nn::kNumGlobal; }
    void forward(int batch) override {
      int left = delays_.slow_batches.load();
      while (left > 0 && !delays_.slow_batches.compare_exchange_weak(left, left - 1)) {}
      const int us = left > 0 ? delays_.slow_us.load() : delays_.fast_us.load();
      if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
      for (int i = 0; i < batch; ++i) {
        float* out = policy_.data() + i * (n_ * n_ + 1);
        std::fill(out, out + n_ * n_ + 1, -10.0f);
        out[a_] = 8.0f;
        out[b_] = 3.0f;
      }
    }
    const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
    float score(int i) const override { return score_[i]; }

   private:
    Delays& delays_;
    int n_, a_, b_;
    std::vector<int16_t> raw_;
    std::vector<float> global_, policy_, score_;
  };
  class WakingBackend final : public InferenceBackend {
   public:
    WakingBackend(Delays& delays, int a, int b) : delays_(delays), a_(a), b_(b) {}
    std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
      return std::make_unique<WakingLane>(delays_, n, batch, a_, b_);
    }

   private:
    Delays& delays_;
    int a_, b_;
  };

  const int ia = point_index(make_point(4, 4), 9), ib = point_index(make_point(2, 2), 9);
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  cfg.random_symmetry = false;

  {
    // The speed of the previous search shows the leader can still be caught.
    Delays delays;
    delays.slow_us = 3000;
    delays.fast_us = 300;
    WakingBackend backend(delays, ia, ib);
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_root(Game(9, 0.0));
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, 0.60});
    CHECK(s.last_stats().seconds >= 0.20);
    const int tree = s.root_visits();
    const double speed = tree / s.last_stats().seconds;

    delays.slow_batches = 40;
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, 3.0 * tree / speed});
    const int added = s.root_visits() - tree;
    std::printf("waking GPU: tree of %d visits, added %d in %.3fs\n", tree, added, s.last_stats().seconds);
    CHECK(added > tree / 4);
    CHECK(s.validate());

    // A search that ends just after the wake-up period, still slow, must not teach the
    // next search that the GPU is slow. A new root keeps its lead small until then.
    const int before_short = s.root_visits();
    delays.slow_batches = 1 << 30;
    s.set_root(Game(9, 0.0));
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, 0.16});
    const double short_seconds = s.last_stats().seconds;
    std::printf("short slow search: ended after %.3fs\n", short_seconds);
    CHECK(short_seconds >= 0.10);
    CHECK(s.validate());
    // On a machine so loaded that the search ran past 0.2s, it measured a real slow speed.
    if (short_seconds < 0.20) {
      delays.slow_batches = 0;
      s.run(SearchLimits{2 * before_short});  // Regrows the tree with no clock, which measures no speed.
      delays.slow_batches = 40;
      const int grown = s.root_visits();
      s.run(SearchLimits{SearchLimits::kNoVisitLimit, 3.0 * grown / speed});
      const int regrown = s.root_visits() - grown;
      std::printf("after the short search: tree of %d visits, added %d\n", grown, regrown);
      CHECK(regrown > grown / 4);
      CHECK(s.validate());
    }

    // When the leader really is out of reach, the search stops at its first check.
    delays.slow_batches = 0;
    const int before = s.root_visits();
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, 0.5 * before / speed});
    std::printf("out of reach: added %d visits to %d\n", s.root_visits() - before, before);
    CHECK(s.last_stats().early_stopped);
    CHECK(s.root_visits() - before < 256);
    CHECK(s.validate());
  }

  {
    // With no earlier search to go by, the first slow batches are not trusted.
    Delays delays;
    delays.slow_us = 6000;
    delays.slow_batches = 1 << 30;
    WakingBackend backend(delays, ia, ib);
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_root(Game(9, 0.0));
    delays.slow_batches = 0;  // Grows the tree with no clock, which measures no speed.
    s.run(SearchLimits{400});
    delays.slow_batches = 1 << 30;
    s.run(SearchLimits{SearchLimits::kNoVisitLimit, 0.12});
    std::printf("no known speed: stopped after %.3fs of a 0.12s budget\n", s.last_stats().seconds);
    CHECK(s.last_stats().seconds >= 0.10);
    CHECK(s.last_stats().seconds < 0.12 + TIME_SLACK);
    CHECK(s.validate());
  }
}

void test_ponder_search() {
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;

  {
    // It ends promptly when asked, and the real search continues from its tree.
    FakeBackend backend;
    backend.fixed_delay_us = 200;
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_root(Game(9, 0.0));
    s.run(SearchLimits{500});
    const int before = s.root_visits();
    std::atomic<bool> stop{false};
    SearchLimits limits{SearchLimits::kNoVisitLimit, 30.0};
    limits.ponder_stop = &stop;
    std::thread ponder([&] { s.run(limits); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto asked = std::chrono::steady_clock::now();
    stop = true;
    ponder.join();
    const double latency = std::chrono::duration<double>(std::chrono::steady_clock::now() - asked).count();
    std::printf("ponder: %d visits became %d, stopped in %.1f ms\n", before, s.root_visits(), 1000 * latency);
    CHECK(latency < TIME_SLACK);
    CHECK(s.root_visits() > before + 100);
    CHECK(!s.last_stats().early_stopped);
    CHECK(s.validate());

    // Asked to stop before it starts, it does nothing.
    const int kept = s.root_visits();
    s.run(limits);
    CHECK(s.root_visits() == kept);
    CHECK(s.validate());

    s.advance(s.choose_move());
    s.run(SearchLimits{s.root_visits() + 100});
    CHECK(s.validate());
  }

  {
    // A forced move ends a real search at once, but not a background one.
    FakeBackend backend;
    ParallelSearch s(Params{}, cfg, 3, backend);
    Game g(3, 0.0);
    for (auto [x, y] : {std::pair{1, 0}, {2, 0}, {0, 1}, {1, 1}, {2, 1}, {0, 2}, {1, 2}}) {
      CHECK(g.play(kPass));
      CHECK(g.play(make_point(x, y)));
    }
    s.set_root(g);
    std::atomic<bool> stop{false};
    SearchLimits limits{SearchLimits::kNoVisitLimit, 0.10};
    limits.ponder_stop = &stop;
    s.run(limits);
    CHECK(s.last_stats().seconds >= 0.10);
    CHECK(!s.last_stats().early_stopped);
    CHECK(s.validate());
  }

  {
    // It leaves half the tree memory for the real search.
    FakeBackend backend;
    ParallelConfig small_tree = cfg;
    small_tree.early_stop = false;
    small_tree.max_tree_bytes = uint64_t{8} << 20;
    ParallelSearch s(Params{}, small_tree, 9, backend);
    s.set_root(Game(9, 0.0));
    std::atomic<bool> stop{false};
    SearchLimits limits{SearchLimits::kNoVisitLimit, 30.0};
    limits.ponder_stop = &stop;
    s.run(limits);
    CHECK(s.last_stats().tree_full);
    CHECK(s.tree_bytes() <= small_tree.max_tree_bytes / 2);
    const int pondered = s.root_visits();
    s.run(SearchLimits{SearchLimits::kNoVisitLimit});
    CHECK(s.last_stats().tree_full);
    CHECK(s.root_visits() > pondered);
    CHECK(s.tree_bytes() <= small_tree.max_tree_bytes);
    CHECK(s.validate());
  }
}

// Owns its stones firmly and the empty points by a position-dependent amount. The score is
// the sum of tanh(ownership), as in the real network.
class OwnerLane final : public InferenceLane {
 public:
  OwnerLane(int n, int batch, double black_win)
      : n_(n), black_win_(black_win), raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
        global_(static_cast<size_t>(batch) * nn::kNumGlobal),
        policy_(static_cast<size_t>(batch) * (n * n + 1)), owner_(static_cast<size_t>(batch) * n * n),
        score_(batch), win_(batch) {}
  int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
  float* global(int i) override { return global_.data() + i * nn::kNumGlobal; }
  void set_komi(int, float) override {}
  void forward(int batch) override {
    const int area = n_ * n_;
    for (int i = 0; i < batch; ++i) {
      const int16_t* stones = spatial(i);
      float* policy = policy_.data() + i * (area + 1);
      float* owner = owner_.data() + i * area;
      uint64_t h = 0xcbf29ce484222325ULL;
      for (int p = 0; p < area; ++p) h = (h ^ static_cast<uint16_t>(stones[p])) * 0x100000001b3ULL;
      std::mt19937_64 gen(h);
      float score = 0;
      int own = 0, other = 0;
      for (int p = 0; p < area; ++p) {
        own += stones[p] == 1;
        other += stones[p] == 2;
        owner[p] = stones[p] == 1 ? 6.0f : stones[p] == 2 ? -6.0f : static_cast<float>(gen() % 100) / 100.0f - 0.5f;
        score += std::tanh(owner[p]);
        policy[p] = static_cast<float>(gen() % 1000) / 500.0f;
      }
      policy[area] = -4.0f;
      score_[i] = score;
      // Black moves first, so the mover is Black when both sides have as many stones.
      const bool mover_is_black = own == other;
      win_[i] = static_cast<float>(mover_is_black ? black_win_ : -black_win_);
    }
  }
  const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
  const float* ownership(int i) const override { return owner_.data() + i * n_ * n_; }
  float score(int i) const override { return score_[i]; }
  float win(int i) const override { return win_[i]; }

 private:
  int n_;
  double black_win_;
  std::vector<int16_t> raw_;
  std::vector<float> global_, policy_, owner_, score_, win_;
};

class OwnerBackend final : public InferenceBackend {
 public:
  explicit OwnerBackend(double black_win = 0) : black_win_(black_win) {}
  std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
    return std::make_unique<OwnerLane>(n, batch, black_win_);
  }

 private:
  double black_win_;
};

void test_analysis() {
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  cfg.early_stop = false;
  cfg.track_analysis = true;

  {
    // With K = 0 the mean utility is the mean margin, and ownership sums to it.
    OwnerBackend backend;
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_root(Game(9, 0.0));
    s.run(SearchLimits{3000});
    CHECK(s.validate());
    search::SearchAnalysis a = s.analyze(5);
    CHECK(a.visits == s.root_visits());
    CHECK(!a.has_win);
    CHECK(std::fabs(a.margin_black - s.root_value()) < 1e-6);  // Black is to move.
    CHECK(a.moves.size() == 5);
    for (size_t i = 1; i < a.moves.size(); ++i) CHECK(a.moves[i - 1].visits >= a.moves[i].visits);
    CHECK(a.moves[0].move == s.choose_move());
    CHECK(!a.moves[0].pv.empty());
    double total = 0;
    for (float owner : a.ownership) {
      CHECK(owner >= -1.0f && owner <= 1.0f);
      total += owner;
    }
    std::printf("analysis: margin %.3f, ownership sum %.3f\n", a.margin_black, total);
    CHECK(std::fabs(total - a.margin_black) < 0.05);

    // The kept subtree keeps its analysis, and the search continues from it.
    uint32_t child_visits = a.moves[0].visits;
    const double child_margin = a.moves[0].margin_black;
    s.advance(a.moves[0].move);
    CHECK(s.validate());
    search::SearchAnalysis kept = s.analyze(5);
    CHECK(static_cast<uint32_t>(kept.visits) == child_visits);
    CHECK(std::fabs(kept.margin_black - child_margin) < 1e-9);
    s.run(SearchLimits{kept.visits + 1000});
    CHECK(s.validate());
    CHECK(std::fabs(s.analyze(1).margin_black + s.root_value()) < 1e-6);  // White is to move.
  }

  {
    // The win rate of the utility is recovered at the root and for each move.
    OwnerBackend backend(0.3);
    ParallelSearch s(Params{}, cfg, 9, backend);
    s.set_utility(search::Utility{20, 4.0, 7.0});
    s.set_root(Game(9, 0.0));
    s.run(SearchLimits{2000});
    CHECK(s.validate());
    const search::SearchAnalysis a = s.analyze(82);
    CHECK(a.has_win);
    std::printf("analysis: win %.5f, expected 0.3\n", a.win_black);
    CHECK(std::fabs(a.win_black - 0.3) < 1e-3);
    for (const auto& move : a.moves) CHECK(std::fabs(move.win_black - 0.3) < 1e-3);
  }

  {
    // Ownership comes back to the real board through the random symmetries.
    OwnerBackend backend;
    ParallelConfig symmetric = cfg;
    symmetric.random_symmetry = true;
    ParallelSearch s(Params{}, symmetric, 9, backend);
    Game g(9, 0.0);
    const int bx = 1, by = 2, wx = 6, wy = 3;
    CHECK(g.play(make_point(bx, by)));
    CHECK(g.play(make_point(wx, wy)));
    s.set_root(g);
    s.run(SearchLimits{800});
    CHECK(s.validate());
    const search::SearchAnalysis a = s.analyze(1);
    CHECK(a.ownership[by * 9 + bx] > 0.99f);
    CHECK(a.ownership[wy * 9 + wx] < -0.99f);
    for (auto [x, y] : {std::pair{7, 2}, {1, 6}, {7, 6}, {2, 1}, {6, 1}, {2, 7}, {6, 7}}) {
      CHECK(a.ownership[y * 9 + x] < 0.95f);  // The stone's images on the board.
    }
  }

  {
    // A finished game reports its exact result.
    OwnerBackend backend;
    ParallelSearch s(Params{}, cfg, 3, backend);
    Game g(3, 0.0);
    CHECK(g.play(make_point(1, 1)));
    CHECK(g.play(kPass));
    CHECK(g.play(kPass));
    s.set_root(g);
    s.run(SearchLimits{5});
    CHECK(s.validate());
    const search::SearchAnalysis a = s.analyze(5);
    CHECK(a.margin_black == 9.0);
    for (float owner : a.ownership) CHECK(owner == 1.0f);
    CHECK(a.moves.empty());
  }

  {
    // It can be read during a search, and its memory counts toward the tree limit.
    OwnerBackend backend;
    ParallelConfig small_tree = cfg;
    small_tree.max_tree_bytes = uint64_t{8} << 20;
    ParallelSearch s(Params{}, small_tree, 9, backend);
    s.set_root(Game(9, 0.0));
    std::atomic<bool> done{false};
    std::thread reader([&] {
      int last = 0;
      while (!done.load()) {
        const search::SearchAnalysis a = s.analyze(10);
        CHECK(a.visits >= last);
        last = a.visits;
        if (a.visits > 0) {
          CHECK(std::isfinite(a.margin_black));
          for (float owner : a.ownership) CHECK(std::isfinite(owner) && owner >= -1.0f && owner <= 1.0f);
        }
      }
    });
    s.run(SearchLimits{SearchLimits::kNoVisitLimit});
    done = true;
    reader.join();
    CHECK(s.last_stats().tree_full);
    CHECK(s.tree_bytes() <= small_tree.max_tree_bytes);
    CHECK(s.validate());
  }

  {
    FakeBackend backend;
    ParallelSearch s(Params{}, sequential_config(), 5, backend);
    bool threw = false;
    try {
      s.analyze(1);
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw);  // Off by default.
  }
}

void test_no_new_work_when_target_met() {
  FakeBackend backend;
  ParallelSearch s(Params{}, sequential_config(), 5, backend);
  s.set_root(Game(5, 0.0));
  s.run(SearchLimits{50});
  const long evaluations = backend.evaluations.load();
  s.run(SearchLimits{50});
  s.run(SearchLimits{10});
  CHECK(backend.evaluations.load() == evaluations);
  CHECK(s.root_visits() == 50);
}

void test_failure_is_reported_and_recoverable() {
  FakeBackend backend;
  backend.fail_after = 100;
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 32;
  cfg.batch = 8;
  cfg.early_stop = false;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));
  bool caught = false;
  try {
    s.run(SearchLimits{5000});
  } catch (const std::runtime_error&) {
    caught = true;
  }
  CHECK(caught);
  backend.fail_after = -1;
  s.run(SearchLimits{500});
  CHECK(s.root_visits() == 500);
  CHECK(s.validate());
}

void test_early_stop_keeps_the_move() {
  std::mt19937_64 rng(31);
  long full = 0, stopped = 0, searches = 0, early = 0;
  for (int n : {5, 7, 9}) {
    for (int game = 0; game < 6; ++game) {
      Game position(n, 0.0);
      std::vector<Point> legal;
      PointMask ko;
      const int plies = 2 + static_cast<int>(rng() % (n * n / 2));
      for (int i = 0; i < plies; ++i) {
        position.classify_moves(legal, ko);
        if (legal.empty()) break;
        position.play(legal[rng() % legal.size()]);
      }
      const int visits = 200 + static_cast<int>(rng() % 3000);
      FakeBackend a, b;
      ParallelConfig stop_cfg = sequential_config();
      stop_cfg.early_stop = true;
      ParallelSearch with_stop(Params{}, stop_cfg, n, a), without(Params{}, sequential_config(), n, b);
      with_stop.set_root(position);
      without.set_root(position);
      with_stop.run(SearchLimits{visits});
      without.run(SearchLimits{visits});
      CHECK(with_stop.validate());
      CHECK(with_stop.choose_move() == without.choose_move());
      CHECK(with_stop.root_visits() <= without.root_visits());
      full += without.root_visits();
      stopped += with_stop.root_visits();
      early += with_stop.last_stats().early_stopped;
      ++searches;
    }
  }
  std::printf("early stop: same move in %ld searches, %ld stopped early, visits %ld -> %ld\n",
              searches, early, full, stopped);
  CHECK(early > 0);

  // A parallel search also stops, and its tree stays valid.
  FakeBackend backend;
  ParallelConfig cfg;
  cfg.threads = 4;
  cfg.inflight = 16;
  cfg.batch = 8;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));
  s.run(SearchLimits{20000});
  CHECK(s.validate());
}

void test_ramp_limits_inflight() {
  class CountingLane final : public InferenceLane {
   public:
    CountingLane(int n, int batch, std::atomic<int>& largest)
        : n_(n), largest_(largest), raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n), global_(batch),
          policy_(static_cast<size_t>(batch) * (n * n + 1)), score_(batch) {}
    int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
    float* global(int i) override { return global_.data() + i; }
    void forward(int batch) override {
      int seen = largest_.load();
      while (batch > seen && !largest_.compare_exchange_weak(seen, batch)) {}
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      for (int i = 0; i < batch; ++i) fake_eval(spatial(i), global(i), n_, policy_.data() + i * (n_ * n_ + 1), score_[i]);
    }
    const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
    float score(int i) const override { return score_[i]; }

   private:
    int n_;
    std::atomic<int>& largest_;
    std::vector<int16_t> raw_;
    std::vector<float> global_, policy_, score_;
  };
  class CountingBackend final : public InferenceBackend {
   public:
    std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
      return std::make_unique<CountingLane>(n, batch, largest);
    }
    std::atomic<int> largest{0};
  };
  CountingBackend backend;
  ParallelConfig cfg;
  cfg.threads = 8;
  cfg.inflight = 128;
  cfg.batch = 128;
  cfg.lanes = 1;
  cfg.inflight_scale = 1.0;
  cfg.early_stop = false;
  ParallelSearch s(Params{}, cfg, 9, backend);
  s.set_root(Game(9, 0.0));
  s.run(SearchLimits{400});  // The cap reaches only sqrt(401), about 20.
  CHECK(s.root_visits() == 400);
  CHECK(s.validate());
  std::printf("in-flight ramp: largest batch %d at 400 visits\n", backend.largest.load());
  CHECK(backend.largest.load() <= 28);
}

void test_non_finite_network_output() {
  class BadLane final : public InferenceLane {
   public:
    BadLane(int n, int batch, int mode)
        : n_(n), mode_(mode), raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n), global_(batch),
          policy_(static_cast<size_t>(batch) * (n * n + 1)), score_(batch) {}
    int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
    float* global(int i) override { return global_.data() + i; }
    void forward(int batch) override {
      for (int i = 0; i < batch; ++i) {
        fake_eval(spatial(i), global(i), n_, policy_.data() + i * (n_ * n_ + 1), score_[i]);
        if (mode_ == 0) score_[i] = std::numeric_limits<float>::quiet_NaN();
        if (mode_ == 1) policy_[i * (n_ * n_ + 1) + n_ * n_] = std::numeric_limits<float>::quiet_NaN();
        if (mode_ == 2) policy_[i * (n_ * n_ + 1) + n_ * n_] = std::numeric_limits<float>::infinity();
      }
    }
    const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
    float score(int i) const override { return score_[i]; }

   private:
    int n_, mode_;
    std::vector<int16_t> raw_;
    std::vector<float> global_, policy_, score_;
  };
  class BadBackend final : public InferenceBackend {
   public:
    explicit BadBackend(int mode) : mode_(mode) {}
    std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
      return std::make_unique<BadLane>(n, batch, mode_);
    }

   private:
    int mode_;
  };
  for (int mode = 0; mode < 3; ++mode) {
    BadBackend backend(mode);
    ParallelConfig cfg;
    cfg.threads = 2;
    cfg.inflight = 4;
    cfg.batch = 2;
    cfg.lanes = 1;
    ParallelSearch s(Params{}, cfg, 5, backend);
    s.set_root(Game(5, 0.0));
    bool caught = false;
    try {
      s.run(SearchLimits{100});
    } catch (const std::runtime_error&) {
      caught = true;
    }
    CHECK(caught);
  }
}

void test_symmetry_mapping() {
  // A spike on one canonical move must survive a random symmetry on every evaluation.
  class SpikeLane final : public InferenceLane {
   public:
    SpikeLane(int n, int batch)
        : n_(n), raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n), global_(batch),
          policy_(static_cast<size_t>(batch) * (n * n + 1)), score_(batch) {}
    int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
    float* global(int i) override { return global_.data() + i; }
    void forward(int batch) override {
      const nn::Symmetries symmetries(n_);
      const Game marker = [&] {
        Game g(n_, 0.0);
        g.play(make_point(1, 0));
        return g;
      }();
      for (int b = 0; b < batch; ++b) {
        // Recover the applied symmetry from where the marker stone landed.
        int spot = -1;
        for (int i = 0; i < n_ * n_; ++i) {
          if (spatial(b)[i] != 0) spot = i;
        }
        float* out = policy_.data() + b * (n_ * n_ + 1);
        std::fill(out, out + n_ * n_ + 1, -20.0f);
        for (int s = 0; s < nn::kNumSymmetries; ++s) {
          const uint16_t* map = symmetries.get(s);
          if (map[point_index(make_point(1, 0), n_)] == spot) {
            out[map[point_index(make_point(3, 5), n_)]] = 10.0f;
            break;
          }
        }
        score_[b] = 0;
      }
    }
    const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
    float score(int i) const override { return score_[i]; }

   private:
    int n_;
    std::vector<int16_t> raw_;
    std::vector<float> global_, policy_, score_;
  };
  class SpikeBackend final : public InferenceBackend {
   public:
    std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
      return std::make_unique<SpikeLane>(n, batch);
    }
  };

  SpikeBackend backend;
  ParallelConfig cfg;
  cfg.threads = 2;
  cfg.inflight = 1;
  cfg.batch = 1;
  cfg.lanes = 1;
  for (uint64_t seed = 1; seed <= 16; ++seed) {
    cfg.seed = seed;
    ParallelSearch s(Params{}, cfg, 7, backend);
    Game g(7, 0.0);
    g.play(make_point(1, 0));
    s.set_root(g);
    s.run(SearchLimits{2});
    CHECK(s.choose_move() == make_point(3, 5));
  }
}

}  // namespace

// Every position gets the same margin, and a win prediction that shows which komi arrived.
class WinLane final : public InferenceLane {
 public:
  WinLane(int n, int batch, float margin, float win_value)
      : n_(n), margin_(margin), win_value_(win_value),
        raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
        global_(batch), komi_(batch, 0.0f),
        policy_(static_cast<size_t>(batch) * (n * n + 1), 0.0f) {
    for (int i = 0; i < batch; ++i) policy_[(i + 1) * (n * n + 1) - 1] = 20.0f;  // Prefer to pass.
  }
  int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
  float* global(int i) override { return global_.data() + i; }
  void forward(int) override {}
  const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
  float score(int) const override { return margin_; }
  void set_komi(int i, float komi_for_mover) override { komi_[i] = komi_for_mover; }
  float win(int i) const override { return komi_[i] > 0 ? win_value_ : -win_value_; }

 private:
  int n_;
  float margin_, win_value_;
  std::vector<int16_t> raw_;
  std::vector<float> global_, komi_, policy_;
};

class WinBackend final : public InferenceBackend {
 public:
  WinBackend(float margin, float win_value) : margin_(margin), win_value_(win_value) {}
  std::unique_ptr<InferenceLane> create_lane(int n, int batch) override {
    return std::make_unique<WinLane>(n, batch, margin_, win_value_);
  }
  double win_scale() const override { return 10; }

 private:
  float margin_, win_value_;
};

ParallelConfig single_descent() {
  ParallelConfig cfg;
  cfg.threads = 1;
  cfg.inflight = 1;
  cfg.batch = 1;
  cfg.lanes = 1;
  cfg.collision_limit = 0;
  cfg.early_stop = false;
  cfg.random_symmetry = false;
  return cfg;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-5; }

void test_win_utility() {
  // Network values. With K=20 and C=10 the factor C/(K+C) is 1/3.
  // Black to move with komi 6.5 gets win +0.5, and the White reply gets -0.5.
  {
    WinBackend backend(3, 0.5);
    ParallelSearch s(Params{}, single_descent(), 5, backend);
    s.set_root(Game(5, 0.0));
    s.run(SearchLimits{2});
    CHECK(near(s.root_value(), 0));  // No utility set: pure margin, 3 and -3.

    s.set_utility({0, 10, 6.5});
    CHECK(s.root_visits() == 0);  // Old values no longer apply.
    s.run(SearchLimits{2});
    CHECK(near(s.root_value(), 0));  // K=0 ignores the win prediction.
    CHECK(s.validate());

    s.set_utility({20, 10, 6.5});
    s.run(SearchLimits{2});
    // Root (3 + 20 * 0.5) / 3 = 13/3. The second visit goes to Black's pass. White could then end
    // the game and win on komi, (0 + 20 * 1) / 3 = 20/3, which beats the network's
    // (3 - 20 * 0.5) / 3 = -7/3, so the reply is worth -20/3 to Black.
    CHECK(near(s.root_value(), (13.0 / 3 - 20.0 / 3) / 2));
    CHECK(s.validate());
  }

  // Exact results. Black owns all 9 points of a 3x3 board, and passing ends the game.
  // The finished position has White to move, so its value is from White's side.
  struct Case {
    double komi, white_value;
  };
  const double third = 1.0 / 3;
  for (const Case& c : {Case{6.5, (-9.0 - 20) * third},   // Black wins.
                        Case{9.5, (-9.0 + 20) * third},   // White wins on komi.
                        Case{9.0, -9.0 * third}}) {       // Draw: no win term.
    WinBackend backend(0, 0);
    ParallelSearch s(Params{}, single_descent(), 3, backend);
    Game game(3, 0.0);
    CHECK(game.play(make_point(1, 1)));
    CHECK(game.play(kPass));
    s.set_utility({20, 10, c.komi});
    s.set_root(game);
    s.run(SearchLimits{2});
    CHECK(s.choose_move() == kPass);
    // The root follows White's pass, so its own evaluation (0 from the network) is at least the
    // exact result of Black passing, -white_value.
    CHECK(near(s.root_value(), (std::max(0.0, -c.white_value) - c.white_value) / 2));
    CHECK(s.validate());
  }

  // The tree survives a move under a win utility.
  {
    FakeBackend backend;
    ParallelConfig cfg;
    cfg.threads = 4;
    cfg.inflight = 16;
    cfg.batch = 4;
    cfg.early_stop = false;
    ParallelSearch s(Params{}, cfg, 5, backend);
    s.set_utility({20, 10, 2.5});
    s.set_root(Game(5, 0.0));
    s.run(SearchLimits{400});
    CHECK(s.validate());
    const Point move = s.choose_move();
    s.advance(move);
    CHECK(s.root_visits() > 0);
    CHECK(s.validate());
    s.run(SearchLimits{800});
    CHECK(s.validate());
  }

  // A win weight of zero plays exactly as a search with no utility set.
  {
    FakeBackend a, b;
    ParallelSearch plain(Params{}, single_descent(), 5, a), zero(Params{}, single_descent(), 5, b);
    zero.set_utility({0, 10, 6.5});
    plain.set_root(Game(5, 0.0));
    zero.set_root(Game(5, 0.0));
    plain.run(SearchLimits{500});
    zero.run(SearchLimits{500});
    std::vector<uint32_t> ca(26), cb(26);
    plain.root_visit_counts(ca.data());
    zero.root_visit_counts(cb.data());
    CHECK(ca == cb);
    CHECK(plain.root_value() == zero.root_value());
  }

  // Invalid settings are refused.
  {
    FakeBackend backend;
    ParallelSearch s(Params{}, single_descent(), 5, backend);
    for (const search::Utility& bad :
         {search::Utility{-1, 10, 0}, search::Utility{20, 0, 0},
          search::Utility{20, 10, std::numeric_limits<double>::infinity()},
          search::Utility{std::numeric_limits<double>::quiet_NaN(), 10, 0}}) {
      bool caught = false;
      try {
        s.set_utility(bad);
      } catch (const std::invalid_argument&) {
        caught = true;
      }
      CHECK(caught);
    }
  }

  // An impossible win prediction is an error, not a value.
  {
    WinBackend backend(0, std::numeric_limits<float>::quiet_NaN());
    ParallelSearch s(Params{}, single_descent(), 5, backend);
    s.set_utility({20, 10, 6.5});
    s.set_root(Game(5, 0.0));
    bool caught = false;
    try {
      s.run(SearchLimits{2});
    } catch (const std::runtime_error&) {
      caught = true;
    }
    CHECK(caught);
  }
}

int main() {
  test_win_utility();
  test_matches_sequential_reference({});
  test_matches_sequential_reference({20, 3.4, 7});    // The bots' settings; draws are possible.
  test_matches_sequential_reference({20, 3.4, 0.5});
  test_concurrency_invariants();
  test_batches_form();
  test_time_limit();
  test_tree_memory_limit();
  test_tree_memory_is_recycled();
  test_forced_move_uses_no_clock();
  test_unsettled_extension();
  test_waking_gpu_does_not_end_the_search();
  test_ponder_search();
  test_analysis();
  test_no_new_work_when_target_met();
  test_failure_is_reported_and_recoverable();
  test_early_stop_keeps_the_move();
  test_ramp_limits_inflight();
  test_non_finite_network_output();
  test_symmetry_mapping();
  std::puts("all parallel search tests passed");
  return 0;
}
