#include "gtp/gtp.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace gtp {
namespace {

// Clock management. The reserve covers process and network latency, and planning
// for at least this many more moves means the clock can never be spent in one go.
constexpr double kClockReserveSeconds = 3.0;
constexpr double kExpectedPliesPerPoint = 1.25;
constexpr double kMinMovesToPlan = 12.0;
// Measured lag is reserved for this many of our moves, so that even a very long
// game cannot run the clock out through per-move overhead.
constexpr double kLagHorizonMoves = 120.0;
constexpr int kMinLagSamples = 10;

constexpr const char* kCommands[] = {
    "protocol_version", "name",          "version",   "known_command", "list_commands",
    "quit",             "boardsize",     "clear_board", "komi",        "play",
    "genmove",          "reg_genmove",   "undo",      "showboard",     "final_score",
    "final_status_list", "time_settings", "time_left",
};

std::string lower(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool all_digits(std::string_view text) {
  return !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) {
    return std::isdigit(c) != 0;
  });
}

// Applies the GTP preprocessing rules, then splits on whitespace.
std::vector<std::string> tokenize(std::string_view line) {
  std::vector<std::string> tokens;
  std::string current;
  for (const char raw : line) {
    const unsigned char c = static_cast<unsigned char>(raw);
    if (c == '#') break;
    if (c == '\t' || c == ' ') {
      if (!current.empty()) tokens.push_back(std::move(current));
      current.clear();
    } else if (c > 32 && c != 127) {
      current.push_back(raw);
    }
  }
  if (!current.empty()) tokens.push_back(std::move(current));
  return tokens;
}

std::optional<go::Color> parse_color(std::string_view text) {
  const std::string c = lower(text);
  if (c == "b" || c == "black") return go::kBlack;
  if (c == "w" || c == "white") return go::kWhite;
  return std::nullopt;
}

std::string format_number(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%g", value);
  return buffer;
}

std::optional<double> parse_seconds(const std::string& text) {
  try {
    size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size() || !std::isfinite(value) || value < 0) return std::nullopt;
    return value;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

// CGOS can report a negative clock after a reconnect. Negative means "no limit"
// internally, so it is clamped to zero: out of time, play the minimum search.
std::optional<double> parse_time_left(const std::string& text) {
  try {
    size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size() || !std::isfinite(value)) return std::nullopt;
    return std::max(0.0, value);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

std::optional<int> parse_stones(const std::string& text) {
  if (!all_digits(text) || text.size() > 6) return std::nullopt;
  return std::stoi(text);
}

}  // namespace

std::optional<go::Point> parse_vertex(std::string_view text, int n) {
  const std::string v = lower(text);
  if (v == "pass") return go::kPass;
  if (v.size() < 2 || v.size() > 3 || v[1] == '0' || !all_digits(std::string_view(v).substr(1))) {
    return std::nullopt;
  }
  const char column = v[0];
  if (column < 'a' || column > 't' || column == 'i') return std::nullopt;
  const int x = column - 'a' - (column > 'i' ? 1 : 0);
  const int row = std::stoi(v.substr(1));
  if (x >= n || row < 1 || row > n) return std::nullopt;
  return go::make_point(x, n - row);
}

std::string format_vertex(go::Point p, int n) {
  if (p == go::kPass) return "pass";
  const int index = go::point_index(p, n);
  const int x = index % n, y = index / n;
  std::string out(1, static_cast<char>('A' + x + (x >= 8 ? 1 : 0)));
  out += std::to_string(n - y);
  return out;
}

Engine::Engine(search::InferenceBackend& backend, const Options& options)
    : backend_(backend),
      options_(options),
      n_(options.board_size),
      komi_(options.komi),
      game_(options.board_size, 0.0) {
  if (options_.visits < 2) throw std::invalid_argument("GTP engine needs at least 2 visits");
  reset(n_);
}

void Engine::reset(int n) {
  if (!search_ || n != n_) {
    search::ParallelConfig config = options_.parallel;
    config.seed = options_.seed;
    // Built before the old search is released, so a failure leaves the engine usable.
    search_ = std::make_unique<search::ParallelSearch>(options_.search, config, n, backend_);
  }
  n_ = n;
  game_ = go::Game(n, 0.0);
  history_.clear();
  clocks_.fill(initial_clock_);
  lag_.fill(LagMeter{});
  search_->set_root(game_);
}

void Engine::rebuild() {
  game_ = go::Game(n_, 0.0);
  for (const auto& [color, move] : history_) {
    game_.set_to_move(color);
    if (!game_.play(move)) throw std::logic_error("GTP history contains an illegal move");
  }
  search_->set_root(game_);
}

bool Engine::apply(go::Color color, go::Point move) {
  if (game_.is_over()) return move == go::kPass;  // Extra passes after the end are harmless.
  const bool in_turn = color == game_.to_move();
  go::Game next = game_;
  next.set_to_move(color);
  if (!next.play(move)) return false;
  game_ = std::move(next);
  history_.emplace_back(color, move);
  if (in_turn) {
    search_->advance(move);
  } else {
    search_->set_root(game_);
  }
  return true;
}

std::string Engine::handle_line(std::string_view line) {
  const std::vector<std::string> tokens = tokenize(line);
  if (tokens.empty()) return "";
  std::string id;
  size_t start = 0;
  if (all_digits(tokens[0])) {
    id = tokens[0];
    start = 1;
  }
  if (start >= tokens.size()) return "?" + id + " missing command\n\n";

  const std::vector<std::string> args(tokens.begin() + static_cast<std::ptrdiff_t>(start) + 1,
                                      tokens.end());
  Reply reply{false, ""};
  try {
    reply = dispatch(tokens[start], args);
  } catch (const std::exception& e) {
    reply = {false, std::string("internal error: ") + e.what()};
  }
  return (reply.ok ? "=" : "?") + id + " " + reply.text + "\n\n";
}

Engine::Reply Engine::dispatch(const std::string& command, const std::vector<std::string>& args) {
  if (command == "protocol_version") return {true, "2"};
  if (command == "name") return {true, "dimwit"};
  if (command == "version") return {true, "0.1"};
  if (command == "known_command") {
    if (args.size() != 1) return {false, "syntax error"};
    const bool known = std::find(std::begin(kCommands), std::end(kCommands), args[0]) !=
                       std::end(kCommands);
    return {true, known ? "true" : "false"};
  }
  if (command == "list_commands") {
    std::string out;
    for (const char* name : kCommands) {
      if (!out.empty()) out += '\n';
      out += name;
    }
    return {true, out};
  }
  if (command == "quit") {
    finished_ = true;
    return {true, ""};
  }
  if (command == "boardsize") return cmd_boardsize(args);
  if (command == "clear_board") {
    reset(n_);
    return {true, ""};
  }
  if (command == "komi") return cmd_komi(args);
  if (command == "play") return cmd_play(args);
  if (command == "genmove") return cmd_genmove(args, true);
  if (command == "reg_genmove") return cmd_genmove(args, false);
  if (command == "undo") return cmd_undo();
  if (command == "showboard") return {true, board_text()};
  if (command == "final_score") return cmd_final_score();
  if (command == "final_status_list") return cmd_final_status_list(args);
  if (command == "time_settings") return cmd_time_settings(args);
  if (command == "time_left") return cmd_time_left(args);
  return {false, "unknown command"};
}

Engine::Reply Engine::cmd_boardsize(const std::vector<std::string>& args) {
  if (args.size() != 1 || !all_digits(args[0]) || args[0].size() > 3) {
    return {false, "syntax error"};
  }
  const int n = std::stoi(args[0]);
  if (n < 2 || n > go::kMaxSize) return {false, "unacceptable size"};
  reset(n);
  return {true, ""};
}

Engine::Reply Engine::cmd_komi(const std::vector<std::string>& args) {
  if (args.size() != 1) return {false, "syntax error"};
  try {
    size_t used = 0;
    const double value = std::stod(args[0], &used);
    if (used != args[0].size() || !std::isfinite(value)) return {false, "syntax error"};
    komi_ = value;
  } catch (const std::exception&) {
    return {false, "syntax error"};
  }
  return {true, ""};
}

Engine::Reply Engine::cmd_play(const std::vector<std::string>& args) {
  if (args.size() != 2) return {false, "syntax error"};
  const auto color = parse_color(args[0]);
  const auto vertex = parse_vertex(args[1], n_);
  if (!color || !vertex) return {false, "syntax error"};
  if (!apply(*color, *vertex)) return {false, "illegal move"};
  return {true, ""};
}

Engine::Reply Engine::cmd_genmove(const std::vector<std::string>& args, bool commit) {
  if (args.size() != 1) return {false, "syntax error"};
  const auto color = parse_color(args[0]);
  if (!color) return {false, "syntax error"};
  if (game_.is_over()) return {true, "pass"};

  const go::Color previous = game_.to_move();
  if (*color != previous) {
    game_.set_to_move(*color);
    search_->set_root(game_);
  }

  const auto started = std::chrono::steady_clock::now();
  try {
    search_->run(search::SearchLimits{options_.visits, time_budget(*color)});
  } catch (...) {
    if (*color != previous) {
      game_.set_to_move(previous);
      search_->set_root(game_);
    }
    throw;
  }
  const go::Point move = search_->choose_move();
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (lag_[*color].first_left >= 0) {
    lag_[*color].spent += seconds;
    ++lag_[*color].moves;
  }
  if (options_.verbose) {
    const search::SearchStats& stats = search_->last_stats();
    std::fprintf(stderr, "%s %s: %d visits (%ld new), expected margin for mover %+.1f, %.2fs, "
                 "%.0f evals/s, mean batch %.1f%s\n",
                 *color == go::kBlack ? "B" : "W", format_vertex(move, n_).c_str(),
                 search_->root_visits(), stats.evaluations + stats.terminal_visits,
                 search_->root_value(), seconds, stats.evaluations / std::max(seconds, 1e-9),
                 stats.batches ? static_cast<double>(stats.evaluations) / stats.batches : 0.0,
                 stats.early_stopped ? ", stopped early" : "");
  }

  if (commit) {
    if (!apply(*color, move)) throw std::logic_error("search chose an illegal move");
  } else if (*color != previous) {
    game_.set_to_move(previous);
    search_->set_root(game_);
  }
  return {true, format_vertex(move, n_)};
}

Engine::Reply Engine::cmd_time_settings(const std::vector<std::string>& args) {
  if (args.size() != 3) return {false, "syntax error"};
  const auto main_time = parse_seconds(args[0]);
  const auto byo_time = parse_seconds(args[1]);
  const auto byo_stones = parse_stones(args[2]);
  if (!main_time || !byo_time || !byo_stones) return {false, "syntax error"};
  if (*byo_time > 0 && *byo_stones == 0) {
    initial_clock_ = Clock{};  // GTP's way of saying there is no time limit.
  } else if (*main_time > 0 || *byo_stones == 0) {
    initial_clock_ = Clock{*main_time, 0};
  } else {
    initial_clock_ = Clock{*byo_time, *byo_stones};
  }
  clocks_.fill(initial_clock_);
  lag_.fill(LagMeter{});
  return {true, ""};
}

Engine::Reply Engine::cmd_time_left(const std::vector<std::string>& args) {
  if (args.size() != 3) return {false, "syntax error"};
  const auto color = parse_color(args[0]);
  const auto seconds = parse_time_left(args[1]);
  const auto stones = parse_stones(args[2]);
  if (!color || !seconds || !stones) return {false, "syntax error"};
  clocks_[*color] = Clock{*seconds, *stones};
  if (*stones == 0 && lag_[*color].first_left < 0) lag_[*color].first_left = *seconds;
  return {true, ""};
}

double Engine::time_budget(go::Color color) const {
  if (options_.move_seconds > 0) return options_.move_seconds;
  const Clock& clock = clocks_[color];
  if (clock.seconds < 0) return std::numeric_limits<double>::infinity();
  const LagMeter& meter = lag_[color];
  double lag = 0;
  if (meter.moves >= kMinLagSamples) {
    lag = std::max(0.0, (meter.first_left - clock.seconds - meter.spent) / meter.moves);
  }
  const double own_moves = game_.move_count() / 2.0;
  const double usable =
      clock.seconds - kClockReserveSeconds - lag * std::max(0.0, kLagHorizonMoves - own_moves);
  if (usable <= 0) return 0;
  if (clock.stones > 0) return usable / clock.stones;
  const double plies_left = kExpectedPliesPerPoint * n_ * n_ - game_.move_count();
  return usable / std::max(kMinMovesToPlan, plies_left / 2);
}

Engine::Reply Engine::cmd_undo() {
  if (history_.empty()) return {false, "cannot undo"};
  history_.pop_back();
  rebuild();
  return {true, ""};
}

Engine::Reply Engine::cmd_final_score() const {
  const double margin = game_.board().area_score() - komi_;
  if (margin == 0) return {true, "0"};
  return {true, (margin > 0 ? "B+" : "W+") + format_number(std::fabs(margin))};
}

Engine::Reply Engine::cmd_final_status_list(const std::vector<std::string>& args) const {
  if (args.size() != 1) return {false, "syntax error"};
  const std::string status = lower(args[0]);
  if (status == "dead" || status == "seki") return {true, ""};  // Tromp-Taylor: all stones live.
  if (status != "alive") return {false, "syntax error"};

  std::string out;
  const go::Board& board = game_.board();
  for (int y = 0; y < n_; ++y) {
    for (int x = 0; x < n_; ++x) {
      const go::Point p = go::make_point(x, y);
      if (board.color(p) == go::kEmpty || board.chain_head(p) != p) continue;
      if (!out.empty()) out += '\n';
      go::Point s = p;
      bool first = true;
      do {
        if (!first) out += ' ';
        out += format_vertex(s, n_);
        first = false;
        s = board.next_in_chain(s);
      } while (s != p);
    }
  }
  return {true, out};
}

std::string Engine::board_text() const {
  std::string columns = "   ";
  for (int x = 0; x < n_; ++x) {
    columns += static_cast<char>('A' + x + (x >= 8 ? 1 : 0));
    columns += ' ';
  }
  std::string out = "\n" + columns + "\n";
  const go::Board& board = game_.board();
  for (int y = 0; y < n_; ++y) {
    char label[16];
    std::snprintf(label, sizeof label, "%2d ", n_ - y);
    out += label;
    for (int x = 0; x < n_; ++x) {
      const go::Color c = board.color(go::make_point(x, y));
      out += c == go::kBlack ? 'X' : c == go::kWhite ? 'O' : '.';
      out += ' ';
    }
    out += label;
    out += '\n';
  }
  out += columns + "\n";
  out += game_.to_move() == go::kBlack ? "Black" : "White";
  out += " to move, " + std::to_string(game_.move_count()) + " moves, komi " +
         format_number(komi_);
  return out;
}

}  // namespace gtp
