// Go Text Protocol (version 2) front end for the search.
//
// The search always runs with komi 0, because the network predicts raw area and
// finished games must be scored on the same scale. Komi only affects final_score.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "go/board.h"
#include "search/mcts.h"

namespace gtp {

class Evaluator {
 public:
  virtual ~Evaluator() = default;
  virtual void set_board_size(int n) = 0;
  // policy: receives [n*n+1] logits in canonical order, pass last.
  // score: receives the expected score margin for the player to move.
  virtual void evaluate(const go::Game& game, const go::PointMask& superko,
                        std::vector<float>& policy, float& score) = 0;
};

struct Options {
  int board_size = 9;
  int visits = 800;
  double komi = 7.5;
  uint64_t seed = 1;
  bool verbose = false;  // Logs each generated move to stderr.
  search::Params search;
};

// GTP vertices: columns A-T without I, row 1 at the bottom, or "pass".
std::optional<go::Point> parse_vertex(std::string_view text, int n);
std::string format_vertex(go::Point p, int n);

class Engine {
 public:
  Engine(Evaluator& evaluator, const Options& options);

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
  Reply cmd_undo();
  Reply cmd_final_score() const;
  Reply cmd_final_status_list(const std::vector<std::string>& args) const;
  std::string board_text() const;

  void reset(int n);
  void rebuild();
  bool apply(go::Color color, go::Point move);

  Evaluator& evaluator_;
  Options options_;
  int n_;
  double komi_;
  go::Game game_;
  std::unique_ptr<search::Search> search_;
  std::vector<std::pair<go::Color, go::Point>> history_;
  std::vector<float> policy_;
  bool finished_ = false;
};

}  // namespace gtp
