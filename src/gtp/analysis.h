// Turns a search's analysis into JSON, and records it per game for the local viewer.
#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "go/board.h"
#include "search/parallel.h"

namespace gtp {

// The one-line JSON answer of cgos-genmove_analyze. Win rate, score and ownership are from
// the mover's side, and the score includes komi. A search without a win head sends no win rate.
std::string cgos_analysis_json(const search::SearchAnalysis& analysis, go::Color mover, double komi, int n);

struct AnalysisContext {
  int ply = 0;  // Moves played before this position.
  go::Color to_move = go::kBlack;
  const char* kind = "search";  // "search" for our own move, "ponder" for the opponent's.
  bool final = false;           // False for an update while the search is still running.
  double seconds = 0;
  double clock = -1;  // Seconds left on the mover's clock. Negative if unknown.
};

// A line of the game log. Scores include komi and, like win rates, are from Black's side.
std::string log_analysis_json(const search::SearchAnalysis& analysis, const AnalysisContext& context,
                              double komi, int n);
std::string log_move_json(const go::Game& game, go::Color color, go::Point move, int n);
std::string log_header_json(int n, double komi, double win_weight, const std::string& opponent,
                            const std::string& opponent_rating);
std::string log_result_json(const std::string& result);
std::string log_undo_json(int ply);

// Appends lines to one JSONL file per game on its own thread, so a slow or full disk can
// never delay a move. Lines are dropped if the writer falls too far behind.
class AnalysisLog {
 public:
  explicit AnalysisLog(std::string directory);
  ~AnalysisLog();
  AnalysisLog(const AnalysisLog&) = delete;
  AnalysisLog& operator=(const AnalysisLog&) = delete;

  void new_game();  // The next line starts a new file.
  void add(std::string line);

 private:
  void loop();

  std::string directory_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<std::string> queue_;  // An empty string marks the start of a new game.
  bool closing_ = false;
  std::thread writer_;
};

}  // namespace gtp
