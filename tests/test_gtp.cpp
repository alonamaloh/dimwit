// Protocol and rules tests for the GTP front end, using a fake network.
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "go/board.h"
#include "gtp/gtp.h"
#include "nn/features.h"

using namespace go;
using gtp::Engine;
using gtp::format_vertex;
using gtp::Options;
using gtp::parse_vertex;

#define CHECK(cond)                                                   \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

namespace {

// The mover's Tromp-Taylor margin, from the encoded stone plane (1 own, 2 opponent).
int mover_margin(const int16_t* stones, int n) {
  int margin = 0;
  std::vector<char> seen(n * n, 0);
  std::vector<int> stack;
  for (int start = 0; start < n * n; ++start) {
    if (stones[start] != 0) {
      margin += stones[start] == 1 ? 1 : -1;
      continue;
    }
    if (seen[start]) continue;
    int region = 0;
    bool own = false, opponent = false;
    stack.assign(1, start);
    seen[start] = 1;
    while (!stack.empty()) {
      const int s = stack.back();
      stack.pop_back();
      ++region;
      const int x = s % n, y = s / n;
      const int nx[4] = {x - 1, x + 1, x, x}, ny[4] = {y, y, y - 1, y + 1};
      for (int k = 0; k < 4; ++k) {
        if (nx[k] < 0 || ny[k] < 0 || nx[k] >= n || ny[k] >= n) continue;
        const int q = nx[k] + ny[k] * n;
        own |= stones[q] == 1;
        opponent |= stones[q] == 2;
        if (stones[q] == 0 && !seen[q]) {
          seen[q] = 1;
          stack.push_back(q);
        }
      }
    }
    if (own != opponent) margin += own ? region : -region;
  }
  return margin;
}

class FakeEvaluator final : public search::InferenceBackend {
 public:
  std::unique_ptr<search::InferenceLane> create_lane(int n, int batch) override;
  double win_scale() const override { return scale; }
  double win_komi() const override { return head_komi; }
  int win_board_size() const override { return head_size; }
  bool win_any_komi() const override { return any_komi; }

  std::atomic<int> calls{0};
  std::atomic<float> last_komi{0};
  int sleep_ms = 0;
  double scale = 0;  // Positive pretends the network has a win head.
  double head_komi = 0;
  int head_size = 0;
  bool any_komi = false;
  bool opponent_dead = false;  // The mover is predicted to own the opponent's stones.
  int territory_point = -1;    // An empty point the mover is predicted to own.
};

class FakeLane final : public search::InferenceLane {
 public:
  FakeLane(FakeEvaluator& owner, int n, int batch)
      : owner_(owner),
        n_(n),
        raw_(static_cast<size_t>(batch) * nn::kRawPlanes * n * n),
        global_(static_cast<size_t>(batch) * nn::kNumGlobal),
        policy_(static_cast<size_t>(batch) * (n * n + 1), 0.0f),
        ownership_(static_cast<size_t>(batch) * n * n),
        score_(batch) {}

  int16_t* spatial(int i) override { return raw_.data() + i * nn::kRawPlanes * n_ * n_; }
  float* global(int i) override { return global_.data() + i * nn::kNumGlobal; }
  void forward(int batch) override {
    owner_.calls += batch;
    if (owner_.sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(owner_.sleep_ms));
    for (int i = 0; i < batch; ++i) {
      score_[i] = static_cast<float>(mover_margin(spatial(i), n_));
      const int16_t* stones = spatial(i);
      for (int p = 0; p < n_ * n_; ++p) {
        ownership_[i * n_ * n_ + p] = stones[p] == 1 ? 4.0f
                                      : stones[p] == 2 ? (owner_.opponent_dead ? 4.0f : -4.0f)
                                      : p == owner_.territory_point ? 4.0f : 0.0f;
      }
    }
  }
  const float* policy(int i) const override { return policy_.data() + i * (n_ * n_ + 1); }
  const float* ownership(int i) const override { return ownership_.data() + i * n_ * n_; }
  float score(int i) const override { return score_[i]; }
  void set_komi(int /*i*/, float komi_for_mover) override { owner_.last_komi = komi_for_mover; }

 private:
  FakeEvaluator& owner_;
  int n_;
  std::vector<int16_t> raw_;
  std::vector<float> global_, policy_, ownership_, score_;
};

std::unique_ptr<search::InferenceLane> FakeEvaluator::create_lane(int n, int batch) {
  return std::make_unique<FakeLane>(*this, n, batch);
}

Options small(int n, double komi = 7.5) {
  Options options;
  options.board_size = n;
  options.visits = 32;
  options.komi = komi;
  // One leaf at a time keeps these protocol tests deterministic.
  options.parallel.threads = 1;
  options.parallel.inflight = 1;
  options.parallel.batch = 1;
  options.parallel.lanes = 1;
  options.parallel.batch_wait_ms = 0;
  options.parallel.random_symmetry = false;
  options.parallel.early_stop = false;  // These tests count evaluations exactly.
  return options;
}

// Runs a command that must succeed and returns its result text.
std::string ok(Engine& e, const std::string& command) {
  const std::string r = e.handle_line(command);
  if (r.size() < 4 || r.rfind("= ", 0) != 0 || r.substr(r.size() - 2) != "\n\n") {
    std::fprintf(stderr, "command failed: %s -> %s\n", command.c_str(), r.c_str());
    std::exit(1);
  }
  return r.substr(2, r.size() - 4);
}

void fails(Engine& e, const std::string& command, const std::string& message) {
  const std::string expected = "? " + message + "\n\n";
  const std::string r = e.handle_line(command);
  if (r != expected) {
    std::fprintf(stderr, "command %s: expected error '%s', got '%s'\n", command.c_str(),
                 message.c_str(), r.c_str());
    std::exit(1);
  }
}

std::string v(int x, int y, int n) { return format_vertex(make_point(x, y), n); }

void test_protocol() {
  FakeEvaluator net;
  Engine e(net, small(9));
  CHECK(e.handle_line("protocol_version") == "= 2\n\n");
  CHECK(e.handle_line("7 name") == "=7 dimwit\n\n");
  CHECK(e.handle_line("") .empty());
  CHECK(e.handle_line("   # just a comment").empty());
  CHECK(e.handle_line("nonsense") == "? unknown command\n\n");
  CHECK(e.handle_line("3 nonsense") == "?3 unknown command\n\n");
  CHECK(e.handle_line("12") == "?12 missing command\n\n");
  CHECK(ok(e, "known_command play") == "true");
  CHECK(ok(e, "known_command nope") == "false");
  CHECK(ok(e, "list_commands").find("genmove") != std::string::npos);
  CHECK(e.handle_line("5\tplay\tB\tA1  # with a comment\r") == "=5 \n\n");
  fails(e, "play B", "syntax error");
  fails(e, "play X A2", "syntax error");
  fails(e, "play B I5", "syntax error");
  fails(e, "play B A10", "syntax error");
  fails(e, "boardsize 25", "unacceptable size");
  fails(e, "komi abc", "syntax error");
  CHECK(!e.finished());
  CHECK(e.handle_line("quit") == "= \n\n");
  CHECK(e.finished());
}

void test_vertices() {
  CHECK(parse_vertex("A1", 9) == make_point(0, 8));
  CHECK(parse_vertex("a1", 9) == make_point(0, 8));
  CHECK(parse_vertex("J9", 9) == make_point(8, 0));
  CHECK(parse_vertex("H5", 9) == make_point(7, 4));
  CHECK(parse_vertex("T19", 19) == make_point(18, 0));
  CHECK(parse_vertex("PASS", 9) == kPass);
  for (const char* bad : {"I5", "K1", "A10", "A0", "A01", "5A", "", "A", "Z3"}) {
    CHECK(!parse_vertex(bad, 9).has_value());
  }
  CHECK(format_vertex(kPass, 9) == "pass");
  for (int n : {2, 5, 9, 13, 19}) {
    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) {
        const Point p = make_point(x, y);
        CHECK(parse_vertex(format_vertex(p, n), n) == p);
      }
    }
  }
}

void test_rules() {
  const int n = 5;
  FakeEvaluator net;
  Engine e(net, small(n));
  const auto play = [&](const char* color, int x, int y) {
    ok(e, std::string("play ") + color + " " + v(x, y, n));
  };

  // Simple ko: the immediate retake repeats a position.
  play("B", 1, 0); play("W", 2, 0); play("B", 0, 1); play("W", 1, 1);
  play("B", 1, 2); play("W", 3, 1); play("B", 4, 4); play("W", 2, 2);
  const std::string before_capture = ok(e, "showboard");
  play("B", 2, 1);
  fails(e, "play W " + v(1, 1, n), "illegal move");
  fails(e, "play B " + v(2, 1, n), "illegal move");  // Occupied.

  // Undo brings the captured stone back.
  ok(e, "undo");
  CHECK(ok(e, "showboard") == before_capture);
  play("B", 2, 1);
  play("W", 4, 3); play("B", 0, 4);
  play("W", 1, 1);  // The ko is legal once the position has changed.

  // Suicide is illegal.
  ok(e, "clear_board");
  ok(e, "boardsize 3");
  ok(e, "play B " + v(1, 0, 3));
  ok(e, "play W " + v(2, 2, 3));
  ok(e, "play B " + v(0, 1, 3));
  fails(e, "play W " + v(0, 0, 3), "illegal move");
}

void test_scoring() {
  FakeEvaluator net;
  Engine e(net, small(3, 0.0));
  ok(e, "play B B2");
  CHECK(ok(e, "final_score") == "B+9");
  ok(e, "komi 7.5");
  CHECK(ok(e, "final_score") == "B+1.5");
  ok(e, "komi 9");
  CHECK(ok(e, "final_score") == "0");
  ok(e, "komi 10.5");
  CHECK(ok(e, "final_score") == "W+1.5");
  CHECK(ok(e, "final_status_list alive") == "B2");
  CHECK(ok(e, "final_status_list dead").empty());
  CHECK(ok(e, "final_status_list seki").empty());
  fails(e, "final_status_list maybe", "syntax error");
  CHECK(ok(e, "final_status B2") == "alive");
  CHECK(ok(e, "final_status C3") == "dame");
  fails(e, "final_status pass", "syntax error");
  fails(e, "final_status", "syntax error");
  CHECK(ok(e, "known_command final_status") == "true");

  // Dead stones are reported, and the score stays strict Tromp-Taylor.
  FakeEvaluator dead_net;
  dead_net.opponent_dead = true;
  dead_net.territory_point = 12;  // The center, which every symmetry leaves in place.
  Engine judged(dead_net, small(5, 0.5));
  ok(judged, "play B B2");
  ok(judged, "play W D4");
  ok(judged, "play B C2");  // White to move, so Black's chain is the one predicted dead.
  CHECK(ok(judged, "final_status C3") == "white_territory");
  CHECK(ok(judged, "final_status B2") == "dead");
  CHECK(ok(judged, "final_status C2") == "dead");
  CHECK(ok(judged, "final_status D4") == "alive");
  CHECK(ok(judged, "final_status_list alive") == "D4");
  const std::string dead_list = ok(judged, "final_status_list dead");
  CHECK(dead_list.find("B2") != std::string::npos && dead_list.find("C2") != std::string::npos);
  CHECK(dead_list.find('\n') == std::string::npos);  // One chain, on one line.
  CHECK(ok(judged, "final_score") == "B+0.5");  // Two stones to one, less komi.
}

void test_undo_and_turns() {
  FakeEvaluator net;
  Engine e(net, small(5));
  const std::string empty = ok(e, "showboard");
  fails(e, "undo", "cannot undo");
  ok(e, "play B A1");
  ok(e, "play B B1");  // GTP allows the same color twice.
  ok(e, "play W C1");
  CHECK(ok(e, "genmove W") != "");
  ok(e, "undo");
  ok(e, "undo");
  ok(e, "undo");
  ok(e, "undo");
  CHECK(ok(e, "showboard") == empty);

  ok(e, "play B C3");
  const std::string board = ok(e, "showboard");
  CHECK(ok(e, "reg_genmove B") != "");  // Out of turn, and must not change anything.
  CHECK(ok(e, "showboard") == board);
  CHECK(ok(e, "reg_genmove W") != "");
  CHECK(ok(e, "showboard") == board);

  ok(e, "clear_board");
  CHECK(ok(e, "showboard") == empty);
}

void test_game_end() {
  FakeEvaluator net;
  Engine e(net, small(3, 0.5));
  ok(e, "play B B2");
  ok(e, "play W pass");
  ok(e, "play B pass");
  CHECK(ok(e, "genmove W") == "pass");
  ok(e, "play W pass");  // Extra passes after the end are harmless.
  fails(e, "play W A1", "illegal move");
  CHECK(ok(e, "final_score") == "B+8.5");
  ok(e, "undo");
  ok(e, "play B A1");  // Undoing the last pass reopens the game.
}

void test_komi_does_not_change_play() {
  FakeEvaluator a_net, b_net;
  Engine a(a_net, small(5, 0.0)), b(b_net, small(5, 100.0));
  for (int ply = 0; ply < 40; ++ply) {
    const std::string color = ply % 2 == 0 ? "B" : "W";
    const std::string move_a = ok(a, "genmove " + color);
    const std::string move_b = ok(b, "genmove " + color);
    CHECK(move_a == move_b);
  }
}

void test_win_weight() {
  Options options = small(5, 6.5);
  options.win_weight = 20;

  FakeEvaluator plain;  // No win head.
  bool refused = false;
  try {
    Engine engine(plain, options);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);

  options.win_weight = -1;
  FakeEvaluator negative;
  negative.scale = 4;
  refused = false;
  try {
    Engine engine(negative, options);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  CHECK(refused);

  // The head is valid only at the komi and size it was validated for.
  options.win_weight = 20;
  for (const auto& [head_komi, head_size] : {std::pair<double, int>{7.0, 5}, std::pair<double, int>{6.5, 9}}) {
    FakeEvaluator wrong;
    wrong.scale = 4;
    wrong.head_komi = head_komi;
    wrong.head_size = head_size;
    refused = false;
    try {
      Engine engine(wrong, options);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    CHECK(refused);
  }

  FakeEvaluator with_head;
  with_head.scale = 4;
  with_head.head_komi = 6.5;
  with_head.head_size = 5;
  Engine engine(with_head, options);
  ok(engine, "genmove B");
  ok(engine, "genmove W");
  fails(engine, "komi 7", "unacceptable komi");
  fails(engine, "boardsize 7", "unacceptable size");
  CHECK(ok(engine, "showboard").find("komi 6.5") != std::string::npos);
  // Repeating the valid settings keeps the game, as servers do before each game.
  ok(engine, "komi 6.5");
  ok(engine, "genmove B");
  ok(engine, "undo");
  ok(engine, "genmove B");
  ok(engine, "boardsize 5");
  ok(engine, "genmove B");
  ok(engine, "clear_board");
  ok(engine, "genmove B");

  // A final-margin head reads any komi, and the search passes a new komi on to it.
  FakeEvaluator margin_head;
  margin_head.scale = 4;
  margin_head.any_komi = true;
  margin_head.head_size = 5;
  Options margin_options = small(5, 6.5);
  margin_options.win_weight = 20;
  Engine margin_engine(margin_head, margin_options);
  ok(margin_engine, "komi 3.5");
  ok(margin_engine, "genmove B");
  const float seen_komi = margin_head.last_komi;
  CHECK(seen_komi == 3.5f || seen_komi == -3.5f);
  fails(margin_engine, "boardsize 7", "unacceptable size");

  // A score engine still accepts any komi and size from a network with a head.
  Options score = small(5, 6.5);
  FakeEvaluator unused_head;
  unused_head.scale = 4;
  unused_head.head_komi = 6.5;
  unused_head.head_size = 5;
  Engine score_engine(unused_head, score);
  ok(score_engine, "komi 7.5");
  ok(score_engine, "boardsize 7");
  ok(score_engine, "genmove B");
}

void test_time_management() {
  FakeEvaluator net;
  Engine e(net, small(5));
  fails(e, "time_settings 300 0", "syntax error");
  fails(e, "time_settings -1 0 0", "syntax error");
  fails(e, "time_left B x 0", "syntax error");
  fails(e, "time_left Q 10 0", "syntax error");

  // Plenty of time: the visit limit decides.
  ok(e, "time_settings 300 0 0");
  net.calls = 0;
  ok(e, "genmove B");
  CHECK(net.calls > 20);

  // Inside the reserve: only the minimum search.
  ok(e, "time_left W 2 0");
  net.calls = 0;
  ok(e, "genmove W");
  CHECK(net.calls <= 2);

  // A new game restores the full clock.
  ok(e, "clear_board");
  net.calls = 0;
  ok(e, "genmove B");
  CHECK(net.calls > 20);

  // GTP's "no time limit" form.
  ok(e, "time_settings 0 1 0");
  ok(e, "clear_board");
  net.calls = 0;
  ok(e, "genmove B");
  CHECK(net.calls > 20);

  // A negative clock from a reconnect means out of time, not unlimited.
  ok(e, "clear_board");
  ok(e, "time_settings 300 0 0");
  ok(e, "time_left B -5 0");
  net.calls = 0;
  ok(e, "genmove B");
  CHECK(net.calls <= 2);

  // Heavy per-move lag is reserved for, so the search drops to the minimum.
  FakeEvaluator laggy;
  Engine lagged(laggy, small(9));
  ok(lagged, "time_settings 300 0 0");
  for (int i = 0; i < 12; ++i) {
    ok(lagged, "time_left B " + std::to_string(300 - 5 * i) + " 0");
    ok(lagged, "genmove B");
    ok(lagged, "play W pass");
  }
  ok(lagged, "time_left B 240 0");
  laggy.calls = 0;
  ok(lagged, "genmove B");
  CHECK(laggy.calls <= 2);

  // A real clock stops a search that would otherwise run for minutes.
  FakeEvaluator slow;
  slow.sleep_ms = 2;
  Options options = small(9);
  options.visits = 100000;
  Engine timed(slow, options);
  ok(timed, "time_settings 300 0 0");
  ok(timed, "time_left B 9 0");  // 6 usable seconds, one twelfth of them per move: 0.5s.
  const auto started = std::chrono::steady_clock::now();
  ok(timed, "genmove B");
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  std::printf("clock test: planned 0.50s, used %.2fs\n", seconds);
  CHECK(seconds > 0.40 && seconds < 0.70);

  // A larger board divides the clock over proportionally more moves.
  FakeEvaluator slow_large;
  slow_large.sleep_ms = 2;
  Options large_options = small(19);
  large_options.visits = 100000;
  Engine large(slow_large, large_options);
  ok(large, "time_settings 300 0 0");
  ok(large, "time_left B 30 0");  // 27 usable seconds over 53.5 moves: about 0.5s.
  const auto large_started = std::chrono::steady_clock::now();
  ok(large, "genmove B");
  const double large_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - large_started).count();
  std::printf("19x19 clock test: planned 0.50s, used %.2fs\n", large_seconds);
  CHECK(large_seconds > 0.40 && large_seconds < 0.75);

  // The fraction of the clock is configurable.
  FakeEvaluator slow_fraction;
  slow_fraction.sleep_ms = 2;
  Options fraction_options = small(9);
  fraction_options.visits = 100000;
  fraction_options.moves_to_plan = 24;
  Engine fraction(slow_fraction, fraction_options);
  ok(fraction, "time_settings 300 0 0");
  ok(fraction, "time_left B 9 0");  // 6 usable seconds over 24 moves: 0.25s.
  const auto fraction_started = std::chrono::steady_clock::now();
  ok(fraction, "genmove B");
  const double fraction_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - fraction_started).count();
  std::printf("1/24 clock test: planned 0.25s, used %.2fs\n", fraction_seconds);
  CHECK(fraction_seconds > 0.20 && fraction_seconds < 0.45);

  // The reserve is configurable for short clocks, and fractional seconds are honored.
  FakeEvaluator slow_reserve;
  slow_reserve.sleep_ms = 2;
  Options reserve_options = small(9);
  reserve_options.visits = 100000;
  reserve_options.clock_reserve_seconds = 0.5;
  Engine reserve(slow_reserve, reserve_options);
  ok(reserve, "time_settings 10 0 0");
  ok(reserve, "time_left B 6.5 0");  // 6 usable seconds, one twelfth of them per move: 0.5s.
  const auto reserve_started = std::chrono::steady_clock::now();
  ok(reserve, "genmove B");
  const double reserve_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - reserve_started).count();
  std::printf("short-clock test: planned 0.50s, used %.2fs\n", reserve_seconds);
  CHECK(reserve_seconds > 0.40 && reserve_seconds < 0.70);

  // A controller that never sends time_left still gets a clock that runs down.
  FakeEvaluator slow_tracked;
  slow_tracked.sleep_ms = 2;
  Options tracked_options = small(9);
  tracked_options.visits = 100000;
  tracked_options.clock_reserve_seconds = 0.5;
  Engine tracked(slow_tracked, tracked_options);
  ok(tracked, "time_settings 3 0 0");  // At most 2.5 seconds of search, however long the game.
  const auto tracked_started = std::chrono::steady_clock::now();
  for (int i = 0; i < 24; ++i) {
    ok(tracked, "genmove B");
    ok(tracked, "play W pass");
  }
  const double tracked_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tracked_started).count();
  std::printf("self-tracked clock test: 3s clock, used %.2fs over 24 moves\n", tracked_seconds);
  CHECK(tracked_seconds < 3.0);

  // An extension never spends more than its multiple of the budget.
  FakeEvaluator slow_extended;
  slow_extended.sleep_ms = 2;
  Options extended_options = small(9);
  extended_options.visits = 100000;
  extended_options.unsettled_extension = 3;
  Engine extended(slow_extended, extended_options);
  ok(extended, "time_settings 300 0 0");
  ok(extended, "time_left B 9 0");  // Between 0.5s and 1.5s, depending on the position.
  const auto extended_started = std::chrono::steady_clock::now();
  ok(extended, "genmove B");
  const double extended_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - extended_started).count();
  std::printf("extension clock test: limits 0.50s and 1.50s, used %.2fs\n", extended_seconds);
  CHECK(extended_seconds > 0.40 && extended_seconds < 1.75);

  // With no visit limit, the clock alone ends the search.
  FakeEvaluator open_net;
  Options open_options = small(5);
  open_options.visits = 0;
  Engine open(open_net, open_options);
  ok(open, "time_settings 300 0 0");
  ok(open, "time_left B 9 0");
  ok(open, "genmove B");
  CHECK(open_net.calls > 1000);

  // Without a clock, the default visit count applies instead of searching forever.
  ok(open, "time_settings 0 1 0");
  ok(open, "clear_board");
  open_net.calls = 0;
  ok(open, "genmove B");
  CHECK(open_net.calls > 400 && open_net.calls <= 800);
}

void test_pondering() {
  // True if the network is called again within two seconds.
  const auto evaluates = [](FakeEvaluator& net) {
    const int before = net.calls;
    for (int i = 0; i < 2000 && net.calls == before; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return net.calls != before;
  };
  // True if the network stays quiet.
  const auto idle = [](FakeEvaluator& net) {
    const int before = net.calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    return net.calls == before;
  };

  FakeEvaluator net;
  net.sleep_ms = 1;
  Options options = small(9);
  options.visits = 0;
  options.ponder = true;
  {
    Engine e(net, options);
    CHECK(ok(e, "known_command cgos-gameover") == "true");
    ok(e, "time_settings 300 0 0");
    CHECK(idle(net));  // Nothing to ponder before our first move.

    // It searches after a generated move, and the opponent's move ends that.
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
    ok(e, "play W pass");
    CHECK(idle(net));

    // So does the end of the game on the server.
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
    ok(e, "cgos-gameover W+Resign");
    CHECK(idle(net));

    // Commands that change the position are safe while pondering.
    ok(e, "clear_board");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
    ok(e, "undo");
    CHECK(idle(net));
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
    ok(e, "boardsize 7");
    CHECK(idle(net));
    ok(e, "boardsize 9");

    // A finished game gives nothing to ponder.
    ok(e, "play B pass");
    ok(e, "play W pass");
    CHECK(ok(e, "genmove B") == "pass");
    CHECK(idle(net));

    // Neither does a game with no clock.
    ok(e, "time_settings 0 1 0");
    ok(e, "clear_board");
    ok(e, "genmove B");
    CHECK(idle(net));

    // Quitting ends it.
    ok(e, "time_settings 300 0 0");
    ok(e, "clear_board");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
    CHECK(e.handle_line("quit") == "= \n\n");
    CHECK(idle(net));
  }

  {
    // So does destroying the engine while it ponders.
    Engine e(net, options);
    ok(e, "time_settings 300 0 0");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(evaluates(net));
  }
  CHECK(idle(net));

  {
    // A fixed visit count leaves the search no reason to ponder.
    Options limited = options;
    limited.visits = 32;
    Engine e(net, limited);
    ok(e, "time_settings 300 0 0");
    ok(e, "genmove B");
    CHECK(idle(net));
  }

  // Off by default.
  Options off = options;
  off.ponder = false;
  Engine quiet(net, off);
  ok(quiet, "time_settings 300 0 0");
  ok(quiet, "time_left B 5 0");
  ok(quiet, "genmove B");
  CHECK(idle(net));

  // A whole game against an engine that answers at once.
  FakeEvaluator a_net, b_net;
  Options ponderer = small(5);
  ponderer.visits = 0;
  ponderer.ponder = true;
  ponderer.clock_reserve_seconds = 0.2;
  Engine a(a_net, ponderer);
  Engine b(b_net, small(5));
  ok(a, "time_settings 30 0 0");
  int passes = 0, ply = 0;
  for (; ply < 40 && passes < 2; ++ply) {
    std::string move;
    if (ply % 2 == 0) {
      ok(a, "time_left B 2 0");
      move = ok(a, "genmove B");
      CHECK(b.handle_line("play B " + move) == "= \n\n");
    } else {
      move = ok(b, "genmove W");
      CHECK(a.handle_line("play W " + move) == "= \n\n");
    }
    passes = move == "pass" ? passes + 1 : 0;
  }
  std::printf("pondering game: %d plies\n", ply);
  CHECK(!ok(a, "final_score").empty());
}

void test_analysis_commands() {
  // Publishing the analysis is opt-in.
  {
    FakeEvaluator net;
    Engine e(net, small(5));
    CHECK(ok(e, "known_command cgos-genmove_analyze") == "false");
    CHECK(ok(e, "list_commands").find("genmove_analyze") == std::string::npos);
    fails(e, "cgos-genmove_analyze B", "unknown command");
    CHECK(ok(e, "known_command cgos-opponent_name") == "true");
    ok(e, "cgos-opponent_name someone");
    ok(e, "cgos-opponent_rating 1800?");
  }

  FakeEvaluator net;
  Options options = small(5, 0.5);
  options.send_analysis = true;
  Engine e(net, options);
  CHECK(ok(e, "known_command cgos-genmove_analyze") == "true");
  CHECK(ok(e, "list_commands").find("cgos-genmove_analyze") != std::string::npos);

  // The answer is one line of JSON, then the move, in the form the CGOS client reads.
  const std::string reply = e.handle_line("cgos-genmove_analyze B");
  CHECK(reply.rfind("= \n{", 0) == 0);
  CHECK(reply.substr(reply.size() - 2) == "\n\n");
  const size_t json_start = 3, json_end = reply.find('\n', json_start);
  const std::string json = reply.substr(json_start, json_end - json_start);
  CHECK(json.back() == '}');
  CHECK(json.find("\"winrate\"") == std::string::npos);  // No win head here.
  CHECK(json.find("\"score\":") != std::string::npos);
  CHECK(json.find("\"visits\":") != std::string::npos);
  CHECK(json.find("\"moves\":[{\"move\":") != std::string::npos);
  const size_t owner = json.find("\"ownership\":\"");
  CHECK(owner != std::string::npos);
  const size_t owner_start = owner + 13, owner_end = json.find('"', owner_start);
  CHECK(owner_end - owner_start == 25);
  const size_t play = json_end + 1;
  CHECK(reply.compare(play, 5, "play ") == 0);
  const std::string move = reply.substr(play + 5, reply.size() - play - 7);
  CHECK(parse_vertex(move, 5).has_value());

  // It plays the move, as genmove does.
  CHECK(ok(e, "showboard").find("1 moves") != std::string::npos);
  ok(e, "play W pass");
  ok(e, "play B pass");
  ok(e, "play W pass");
  CHECK(e.handle_line("cgos-genmove_analyze B") == "= \n{}\nplay pass\n\n");
}

void test_analysis_log() {
  namespace fs = std::filesystem;
  const fs::path directory = fs::temp_directory_path() / ("dimwit_log_test_" + std::to_string(::getpid()));
  fs::remove_all(directory);
  {
    FakeEvaluator net;
    net.sleep_ms = 1;
    Options options = small(5, 0.5);
    options.visits = 0;
    options.ponder = true;
    options.analysis_dir = directory.string();
    Engine e(net, options);
    ok(e, "cgos-opponent_name rival");
    ok(e, "cgos-opponent_rating 1800?");
    ok(e, "time_settings 300 0 0");
    ok(e, "clear_board");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    // Long enough for the monitor to record the search in progress.
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    ok(e, "play W pass");
    ok(e, "undo");
    ok(e, "play W pass");
    ok(e, "cgos-gameover B+Resign");

    // A game with no moves leaves no file.
    ok(e, "clear_board");
    ok(e, "clear_board");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    CHECK(e.handle_line("quit") == "= \n\n");
  }

  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(directory)) files.push_back(entry.path());
  std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
    const auto number = [](const fs::path& p) {
      const std::string stem = p.stem().string();
      return std::stoi(stem.substr(stem.rfind('-') + 1));
    };
    return number(a) < number(b);
  });
  CHECK(files.size() == 2);
  const auto read_lines = [](const fs::path& path) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line);) lines.push_back(line);
    return lines;
  };
  const std::vector<std::string> first = read_lines(files[0]);
  const auto count = [&first](const std::string& text) {
    return std::count_if(first.begin(), first.end(),
                         [&text](const std::string& line) { return line.find(text) != std::string::npos; });
  };
  CHECK(first[0].rfind("{\"type\":\"game\"", 0) == 0);
  CHECK(first[0].find("\"opponent\":\"rival\",\"opponent_rating\":\"1800?\"") != std::string::npos);
  for (const std::string& line : first) CHECK(line.front() == '{' && line.back() == '}');
  CHECK(count("\"type\":\"game\"") == 1);
  CHECK(count("\"kind\":\"search\",\"final\":true") == 1);
  CHECK(count("\"kind\":\"ponder\",\"final\":false") >= 1);
  CHECK(count("\"kind\":\"ponder\",\"final\":true") == 1);
  CHECK(count("\"type\":\"move\"") == 3);
  CHECK(count("\"type\":\"undo\",\"ply\":1") == 1);
  CHECK(first.back() == "{\"type\":\"result\",\"result\":\"B+Resign\"}");
  const std::vector<std::string> second = read_lines(files[1]);
  CHECK(second[0].rfind("{\"type\":\"game\"", 0) == 0);
  fs::remove_all(directory);

  // When pondering ends by itself and no command comes, nothing more is recorded.
  {
    FakeEvaluator net;
    Options options = small(5, 0.5);
    options.visits = 0;
    options.ponder = true;
    options.analysis_dir = directory.string();
    options.parallel.max_tree_bytes = uint64_t{1} << 20;  // Fills within moments.
    Engine e(net, options);
    ok(e, "time_settings 300 0 0");
    ok(e, "time_left B 5 0");
    ok(e, "genmove B");
    std::this_thread::sleep_for(std::chrono::milliseconds(3200));
    int updates = 0;
    for (const auto& entry : fs::directory_iterator(directory)) {
      for (const std::string& line : read_lines(entry.path())) {
        updates += line.find("\"kind\":\"ponder\",\"final\":false") != std::string::npos;
      }
    }
    std::printf("updates after pondering ended by itself: %d\n", updates);
    CHECK(updates <= 1);
  }
  fs::remove_all(directory);
}

void test_full_games() {
  int finished = 0;
  for (int n : {3, 5, 7}) {
    FakeEvaluator net;
    Options options = small(n);
    options.seed = 11;
    Engine e(net, options);
    for (int game = 0; game < 5; ++game) {
      ok(e, "clear_board");
      int passes = 0;
      for (int ply = 0; ply < 3 * n * n && passes < 2; ++ply) {
        const std::string move = ok(e, ply % 2 == 0 ? "genmove B" : "genmove W");
        passes = move == "pass" ? passes + 1 : 0;
      }
      finished += passes == 2;
      CHECK(!ok(e, "final_score").empty());
    }
  }
  std::printf("full games through genmove: %d of 15 ended by two passes\n", finished);
}

}  // namespace

int main() {
  test_protocol();
  test_vertices();
  test_rules();
  test_scoring();
  test_undo_and_turns();
  test_game_end();
  test_komi_does_not_change_play();
  test_win_weight();
  test_time_management();
  test_pondering();
  test_analysis_commands();
  test_analysis_log();
  test_full_games();
  std::puts("all GTP tests passed");
  return 0;
}
