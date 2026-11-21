// Go Text Protocol (version 2) front end for the search.
//
// The search always runs with komi 0, because the network predicts raw area and
// finished games must be scored on the same scale. Komi only affects final_score.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "go/board.h"
#include "search/parallel.h"

namespace gtp {

struct Options {
  int board_size = 9;
  int visits = 800;
  double komi = 7.5;
  uint64_t seed = 1;
  bool verbose = false;  // Logs each generated move to stderr.
  double move_seconds = 0;  // If positive, a fixed time per move that overrides the clock.
  search::Params search;
  search::ParallelConfig parallel;
};

// GTP vertices: columns A-T without I, row 1 at the bottom, or "pass".
std::optional<go::Point> parse_vertex(std::string_view text, int n);
std::string format_vertex(go::Point p, int n);

class Engine {
 public:
  Engine(search::InferenceBackend& backend, const Options& options);

  // Handles one input line and returns the complete response, including the
  // terminating blank line. Returns an empty string for blank and comment lines.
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
  Reply cmd_play(const std::vector<std::string>& args);
  Reply cmd_genmove(const std::vector<std::string>& args, bool commit);
  Reply cmd_time_settings(const std::vector<std::string>& args);
  Reply cmd_time_left(const std::vector<std::string>& args);
  Reply cmd_undo();
  Reply cmd_final_score() const;
  Reply cmd_final_status_list(const std::vector<std::string>& args) const;
  std::string board_text() const;

  void reset(int n);
  void rebuild();
  bool apply(go::Color color, go::Point move);
  // Seconds to spend on this move; infinite when there is no clock.
  double time_budget(go::Color color) const;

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
  go::Game game_;
  std::unique_ptr<search::ParallelSearch> search_;
  std::vector<std::pair<go::Color, go::Point>> history_;
  Clock initial_clock_;
  std::array<Clock, 3> clocks_{};  // Indexed by go::Color.
  std::array<LagMeter, 3> lag_{};  // Indexed by go::Color.
  bool finished_ = false;
};

}  // namespace gtp
