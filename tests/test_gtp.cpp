// Protocol and rules tests for the GTP front end, using a fake network.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "go/board.h"
#include "gtp/gtp.h"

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

class FakeEvaluator final : public gtp::Evaluator {
 public:
  void set_board_size(int n) override { n_ = n; }
  void evaluate(const Game& game, const PointMask&, std::vector<float>& policy,
                float& score) override {
    policy.assign(n_ * n_ + 1, 0.0f);
    const int black = game.board().area_score();
    score = static_cast<float>(game.to_move() == kBlack ? black : -black);
  }

 private:
  int n_ = 0;
};

Options small(int n, double komi = 7.5) {
  Options options;
  options.board_size = n;
  options.visits = 32;
  options.komi = komi;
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
  test_full_games();
  std::puts("all GTP tests passed");
  return 0;
}
