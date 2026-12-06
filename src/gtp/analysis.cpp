#include "gtp/analysis.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <exception>
#include <filesystem>
#include <utility>
#include <vector>

#include "gtp/gtp.h"

namespace gtp {
namespace {

constexpr size_t kMaxQueuedLines = 4096;
// As specified by the CGOS analysis extension: -1 is 'A', 0 is 'f' and +1 is '+'.
constexpr char kOwnershipChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+";

void add_number(std::string& out, double value, int decimals) {
  char buffer[48];
  std::snprintf(buffer, sizeof buffer, "%.*f", decimals, value == 0 ? 0.0 : value);
  out += buffer;
}

void add_string(std::string& out, const std::string& text) {
  out += '"';
  for (const char raw : text) {
    const unsigned char c = static_cast<unsigned char>(raw);
    if (c == '"' || c == '\\') {
      out += '\\';
      out += raw;
    } else if (c < 0x20) {
      char buffer[8];
      std::snprintf(buffer, sizeof buffer, "\\u%04x", c);
      out += buffer;
    } else {
      out += raw;
    }
  }
  out += '"';
}

double win_probability(double win) { return std::clamp((win + 1) / 2, 0.0, 1.0); }

const char* color_name(go::Color color) { return color == go::kBlack ? "B" : "W"; }

}  // namespace

std::string cgos_analysis_json(const search::SearchAnalysis& analysis, go::Color mover, double komi, int n) {
  if (analysis.visits == 0) return "{}";
  const double sign = mover == go::kBlack ? 1.0 : -1.0;
  std::string out = "{";
  if (analysis.has_win) {
    out += "\"winrate\":";
    add_number(out, win_probability(sign * analysis.win_black), 4);
    out += ',';
  }
  out += "\"score\":";
  add_number(out, sign * (analysis.margin_black - komi), 2);
  out += ",\"visits\":" + std::to_string(analysis.visits) + ",\"moves\":[";
  for (size_t i = 0; i < analysis.moves.size(); ++i) {
    const search::MoveAnalysis& move = analysis.moves[i];
    if (i > 0) out += ',';
    out += "{\"move\":\"" + format_vertex(move.move, n) + "\"";
    if (analysis.has_win) {
      out += ",\"winrate\":";
      add_number(out, win_probability(sign * move.win_black), 4);
    }
    out += ",\"score\":";
    add_number(out, sign * (move.margin_black - komi), 2);
    out += ",\"prior\":";
    add_number(out, move.prior, 4);
    if (!move.pv.empty()) {
      out += ",\"pv\":\"";
      for (size_t j = 0; j < move.pv.size(); ++j) {
        if (j > 0) out += ' ';
        out += format_vertex(move.pv[j], n);
      }
      out += '"';
    }
    out += ",\"visits\":" + std::to_string(move.visits) + "}";
  }
  out += "],\"ownership\":\"";
  for (const float owner : analysis.ownership) {
    const double share = std::clamp((sign * owner + 1) / 2, 0.0, 1.0);
    out += kOwnershipChars[std::lround(share * 62)];
  }
  out += "\"}";
  return out;
}

std::string log_analysis_json(const search::SearchAnalysis& analysis, const AnalysisContext& context,
                              double komi, int n) {
  std::string out = "{\"type\":\"analysis\",\"ply\":" + std::to_string(context.ply) + ",\"to_move\":\"" +
                    color_name(context.to_move) + "\",\"kind\":\"" + context.kind + "\",\"final\":" +
                    (context.final ? "true" : "false") + ",\"visits\":" + std::to_string(analysis.visits) +
                    ",\"seconds\":";
  add_number(out, context.seconds, 3);
  out += ",\"clock\":";
  if (context.clock >= 0) {
    add_number(out, context.clock, 1);
  } else {
    out += "null";
  }
  out += ",\"score\":";
  add_number(out, analysis.margin_black - komi, 3);
  out += ",\"win\":";
  if (analysis.has_win) {
    add_number(out, win_probability(analysis.win_black), 4);
  } else {
    out += "null";
  }
  out += ",\"ownership\":[";
  for (size_t i = 0; i < analysis.ownership.size(); ++i) {
    if (i > 0) out += ',';
    out += std::to_string(std::lround(analysis.ownership[i] * 100));
  }
  out += "]";
  if (!analysis.critical.empty()) {  // Covariance of ownership with the value: win units, or points.
    out += ",\"critical_units\":\"";
    out += analysis.critical_in_points ? "points" : "win";
    out += "\",\"critical\":[";
    for (size_t i = 0; i < analysis.critical.size(); ++i) {
      if (i > 0) out += ',';
      add_number(out, analysis.critical[i], 4);
    }
    out += "]";
  }
  out += ",\"moves\":[";
  for (size_t i = 0; i < analysis.moves.size(); ++i) {
    const search::MoveAnalysis& move = analysis.moves[i];
    if (i > 0) out += ',';
    out += "{\"move\":\"" + format_vertex(move.move, n) + "\",\"visits\":" + std::to_string(move.visits) +
           ",\"prior\":";
    add_number(out, move.prior, 4);
    out += ",\"score\":";
    add_number(out, move.margin_black - komi, 3);
    out += ",\"win\":";
    if (analysis.has_win) {
      add_number(out, win_probability(move.win_black), 4);
    } else {
      out += "null";
    }
    out += ",\"pv\":[";
    for (size_t j = 0; j < move.pv.size(); ++j) {
      if (j > 0) out += ',';
      out += "\"" + format_vertex(move.pv[j], n) + "\"";
    }
    out += "]";
    if (!move.ownership.empty()) {  // The subtree's mean ownership, as the position's.
      out += ",\"ownership\":[";
      for (size_t i = 0; i < move.ownership.size(); ++i) {
        if (i > 0) out += ',';
        out += std::to_string(std::lround(move.ownership[i] * 100));
      }
      out += "]";
    }
    out += "}";
  }
  out += "]}";
  return out;
}

std::string log_move_json(const go::Game& game, go::Color color, go::Point move, int n) {
  std::string board;
  board.reserve(static_cast<size_t>(n) * n);
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      const go::Color c = game.board().color(go::make_point(x, y));
      board += c == go::kBlack ? 'X' : c == go::kWhite ? 'O' : '.';
    }
  }
  return "{\"type\":\"move\",\"ply\":" + std::to_string(game.move_count()) + ",\"color\":\"" +
         color_name(color) + "\",\"move\":\"" + format_vertex(move, n) + "\",\"to_move\":\"" +
         color_name(game.to_move()) + "\",\"board\":\"" + board + "\"}";
}

std::string log_header_json(int n, double komi, double win_weight, const std::string& opponent,
                            const std::string& opponent_rating) {
  char started[32] = "";
  const std::time_t now = std::time(nullptr);
  std::tm local{};
  if (localtime_r(&now, &local) != nullptr) std::strftime(started, sizeof started, "%Y-%m-%dT%H:%M:%S", &local);
  std::string out = "{\"type\":\"game\",\"version\":1,\"size\":" + std::to_string(n) + ",\"komi\":";
  add_number(out, komi, 1);
  out += ",\"win_weight\":";
  add_number(out, win_weight, 1);
  out += ",\"started\":";
  add_string(out, started);
  out += ",\"started_epoch\":" + std::to_string(static_cast<long long>(now));
  out += ",\"opponent\":";
  add_string(out, opponent);
  out += ",\"opponent_rating\":";
  add_string(out, opponent_rating);
  out += "}";
  return out;
}

std::string log_result_json(const std::string& result) {
  std::string out = "{\"type\":\"result\",\"result\":";
  add_string(out, result);
  out += "}";
  return out;
}

std::string log_undo_json(int ply) { return "{\"type\":\"undo\",\"ply\":" + std::to_string(ply) + "}"; }

AnalysisLog::AnalysisLog(std::string directory) : directory_(std::move(directory)) {
  std::filesystem::create_directories(directory_);
  writer_ = std::thread([this] { loop(); });
}

AnalysisLog::~AnalysisLog() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  wake_.notify_one();
  writer_.join();
}

void AnalysisLog::new_game() { add(""); }

void AnalysisLog::add(std::string line) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // A new-game marker is always kept, so a dropped line cannot merge two games.
    if (queue_.size() >= kMaxQueuedLines && !line.empty()) return;
    queue_.push_back(std::move(line));
  }
  wake_.notify_one();
}

void AnalysisLog::loop() {
  std::FILE* file = nullptr;
  bool failed = false;
  int games = 0;
  std::deque<std::string> batch;
  while (true) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] { return closing_ || !queue_.empty(); });
      if (queue_.empty()) break;  // Closing, with everything written.
      batch.swap(queue_);
    }
    try {
      for (const std::string& line : batch) {
        if (line.empty()) {
          if (file != nullptr) std::fclose(file);
          file = nullptr;
          continue;
        }
        if (failed) continue;
        if (file == nullptr) {
          char stamp[32] = "game";
          const std::time_t now = std::time(nullptr);
          std::tm local{};
          if (localtime_r(&now, &local) != nullptr) std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &local);
          const std::string path = directory_ + "/" + stamp + "-" + std::to_string(::getpid()) + "-" +
                                   std::to_string(++games) + ".jsonl";
          file = std::fopen(path.c_str(), "wx");
          if (file == nullptr) {
            std::fprintf(stderr, "analysis log: cannot create %s; logging stops\n", path.c_str());
            failed = true;
            continue;
          }
        }
        if (std::fputs(line.c_str(), file) == EOF || std::fputc('\n', file) == EOF) {
          std::fprintf(stderr, "analysis log: write failed; logging stops\n");
          std::fclose(file);
          file = nullptr;
          failed = true;
        }
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "analysis log: %s; logging stops\n", e.what());
      failed = true;
    }
    batch.clear();
    if (file != nullptr && std::fflush(file) != 0) {
      std::fprintf(stderr, "analysis log: write failed; logging stops\n");
      std::fclose(file);
      file = nullptr;
      failed = true;
    }
  }
  if (file != nullptr) std::fclose(file);
}

}  // namespace gtp
