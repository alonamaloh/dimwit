// Go Text Protocol (version 2) front end for the search.
//
// The search always runs with komi 0, because the network predicts raw area and
// finished games must be scored on the same scale. Komi only affects final_score.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "go/board.h"
#include "search/parallel.h"

namespace gtp {

class AnalysisLog;

struct Options {
  int board_size = 9;
  // Root visit limit. 0 means none under a clock, and a fixed default without one.
  int visits = 0;
  double komi = 7.5;
  uint64_t seed = 1;
  bool verbose = false;  // Logs each generated move to stderr.
  double move_seconds = 0;  // If positive, a fixed time per move that overrides the clock.
  // In sudden death, a 9x9 move may use 1/moves_to_plan of the usable clock.
  double moves_to_plan = 12;
  double clock_reserve_seconds = 3;  // Never planned for: covers process and network latency.
  // A sudden-death move may take this many times its budget while the search is unsettled.
  double unsettled_extension = 1;
  // K in the search utility (margin + K * win) * C / (K + C). C comes from the network,
  // which must have a win head if K is positive. Only the board size that head was validated
  // for is accepted, and also only its komi unless it is a final-margin head. 0 maximizes
  // score alone.
  double win_weight = 0;
  // Keeps searching after each generated move until the next command. Needs a clock and
  // no visit limit.
  bool ponder = false;
  // Records every game's analysis in this directory for python/tools/watch.py. Empty is off.
  std::string analysis_dir;
  int monitor_ms = 1000;  // How often a running search is reported to the analysis log.
  // Offers cgos-genmove_analyze, so that the CGOS client publishes the analysis with each move.
  bool send_analysis = false;
  // Human-style scoring, for play against people (never self-play or CGOS): the search scores a
  // finished game with the stones the network judges dead removed, as final_status_list reports
  // them, and passing wins ties, so the engine passes when people would instead of capturing
  // stones both sides count as dead. Toggled during a game by dimwit-human_scoring on|off.
  bool human_scoring = false;
  // Resign when the game is settled and lost: ending it now, scored as people would (the stones the network judges
  // dead removed, as human_scoring does), is worth at least the searched move, and that score loses; and the network
  // is sure of every point's owner (ownership within 0.1 of -1, 0 or 1). For CGOS, so
  // the engine does not fill territory in a lost game (the user's rule, 2026-12-05). Never in self-play.
  bool resign_settled = false;
  // Human scoring only: when the game is settled (every point's ownership within 0.1 of -1, 0 or 1), the root's pass
  // gets this many points of bonus in the search's choice of child, so the engine passes first when nothing is left
  // worth more, as people do, instead of playing in its own area (the user's idea, 2026-12-08). 0: off. The search
  // values passing 0.3 to 1 point below a move in its own area in settled positions (self-play never passes early),
  // so 0.1 and 0.3 changed nothing in the user's game and 1 made it pass; a point is also what a dame is worth.
  double settled_pass_bonus = 0.3;
  // With it, the root's pass is searched with at least this prior: the network gives passing almost none (0.0005 in
  // the user's game), so under a time limit the search rarely reached it (the user's idea, 2026-12-08).
  double settled_pass_prior = 0.1;
  // Resign after resign_moves of the engine's own moves in a row with its win probability (the search's win
  // prediction, so only when it values wins) below resign_below. 0: off. The CGOS games of all our bots: 10 moves
  // below 0.5% would have resigned 262 lost games and one draw.
  double resign_below = 0;
  int resign_moves = 10;
  search::Params search;
  search::ParallelConfig parallel;
};

// GTP vertices: columns A-T without I, row 1 at the bottom, or "pass".
std::optional<go::Point> parse_vertex(std::string_view text, int n);
std::string format_vertex(go::Point p, int n);

class Engine {
 public:
  Engine(search::InferenceBackend& backend, const Options& options);
  ~Engine();

  // Handles one input line and returns the complete response, including the
  // terminating blank line. Returns an empty string for blank and comment lines.
  // Any command ends pondering, and a generated move starts it again.
  std::string handle_line(std::string_view line);
  bool finished() const { return finished_; }

 private:
  struct Reply {
    bool ok;
    std::string text;
  };

  Reply dispatch(const std::string& command, const std::vector<std::string>& args);
  Reply cmd_boardsize(const std::vector<std::string>& args);
  Reply cmd_komi(const std::vector<std::string>& args);
  Reply cmd_human_scoring(const std::vector<std::string>& args);
  // With human scoring, marks the chains the network now judges dead, for the search's scoring
  // of finished games. Resets the search tree only when the marking changes.
  void update_dead_stones();
  // The stones the network judges dead now (as update_dead_stones and final_status_list).
  std::shared_ptr<go::PointMask> judged_dead() const;
  std::shared_ptr<go::PointMask> judged_dead(const std::vector<float>& black_ownership) const;
  // resign_settled: whether to resign instead of playing move.
  bool settled_and_lost(go::Point move) const;
  Reply cmd_play(const std::vector<std::string>& args);
  Reply cmd_genmove(const std::vector<std::string>& args, bool commit, bool with_analysis = false);
  Reply cmd_time_settings(const std::vector<std::string>& args);
  Reply cmd_time_left(const std::vector<std::string>& args);
  Reply cmd_undo();
  Reply cmd_final_score() const;
  Reply cmd_final_status(const std::vector<std::string>& args) const;
  Reply cmd_final_status_list(const std::vector<std::string>& args) const;
  // The predicted owner of each point in [-1, 1], positive for Black, over all board symmetries.
  std::vector<float> black_ownership() const;
  // A chain's stones share one fate, so it is dead if its mean predicted ownership is against it.
  bool chain_is_dead(const std::vector<float>& ownership, go::Point head) const;
  std::string board_text() const;

  void reset(int n);
  void rebuild();
  search::Utility utility() const;
  // clock_owner is the side whose clock runs while the search tree is updated.
  bool apply(go::Color color, go::Point move, go::Color clock_owner);
  struct TimeBudget {
    double seconds;           // Infinite when there is no clock.
    double extended_seconds;  // The limit while the search is unsettled.
  };
  TimeBudget time_budget(go::Color color) const;
  void charge_clock(go::Color color, double seconds);
  void start_pondering(bool requested = false);
  void stop_pondering();
  bool knows_command(const std::string& name) const;
  void write_log_header();
  void log_analysis(const search::SearchAnalysis& analysis, const char* kind, bool final, double seconds,
                    double clock, int ply, go::Color to_move);
  // While a search runs, records its analysis about once a second.
  void start_monitor(const char* kind);
  void stop_monitor();

  struct Clock {
    double seconds = -1;  // Negative means no time limit.
    int stones = 0;       // Moves to play within seconds; 0 means sudden death or main time.
  };
  // Measures how much more the clock loses per move than the search itself uses.
  struct LagMeter {
    double first_left = -1;
    double spent = 0;
    int moves = 0;
  };

  search::InferenceBackend& backend_;
  Options options_;
  int n_;
  double komi_;
  // The stones human scoring removes from finished games (human_scoring only).
  std::shared_ptr<const go::PointMask> dead_;
  go::Game game_;
  std::unique_ptr<search::ParallelSearch> search_;
  std::vector<std::pair<go::Color, go::Point>> history_;
  Clock initial_clock_;
  std::array<Clock, 3> clocks_{};  // Indexed by go::Color.
  std::array<LagMeter, 3> lag_{};  // Indexed by go::Color.
  std::array<int, 3> low_streak_{};  // Own moves in a row below resign_below, by color.
  bool finished_ = false;
  std::atomic<bool> ponder_stop_{false};
  std::thread ponder_thread_;  // While joinable, it alone may change search_.
  std::chrono::steady_clock::time_point ponder_started_{};
  std::unique_ptr<AnalysisLog> log_;
  bool log_header_written_ = false;
  std::string opponent_name_, opponent_rating_;
  std::mutex monitor_mutex_;
  std::condition_variable monitor_wake_;
  bool monitor_stop_ = false;
  std::thread monitor_thread_;
};

}  // namespace gtp
