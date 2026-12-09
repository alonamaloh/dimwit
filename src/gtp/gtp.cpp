#include "gtp/gtp.h"

#include "gtp/analysis.h"
#include "nn/features.h"

#include <signal.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace gtp {
namespace {

// Clock management. On 9x9 each move may use 1/Options::moves_to_plan of the clock left
// after the reserve, and usually stops earlier because the runner-up can no longer
// catch the leader. Larger boards scale with their area.
constexpr double kReferenceArea = 81.0;
constexpr int kVisitsWithoutClock = 800;
// Measured lag is reserved for this many of our moves on 9x9, so that even a very
// long game cannot run the clock out through per-move overhead.
constexpr double kLagHorizonMoves = 120.0;
constexpr int kMinLagSamples = 10;
// Frees the GPU if the next command never comes, as when the connection is lost.
constexpr double kMaxPonderSeconds = 600.0;
constexpr int kAnalysisMoves = 10;  // Candidate moves reported to the log and to CGOS.
constexpr float kTerritoryOwnership = 0.5f;  // An empty point this far from zero is territory.

constexpr const char* kCommands[] = {
    "protocol_version", "name",          "version",   "known_command", "list_commands",
    "quit",             "boardsize",     "clear_board", "komi",        "play",
    "genmove",          "reg_genmove",   "undo",      "showboard",     "final_score",
    "final_status",     "final_status_list", "time_settings", "time_left", "cgos-gameover",
    "cgos-opponent_name", "cgos-opponent_rating", "dimwit-human_scoring", "dimwit-analyze",
};
constexpr double kHumanPassBonus = 0.5;  // Points: passing wins ties, never a real point of area.
constexpr double kSettledTolerance = 0.5;  // Points of margin: resign_settled's allowance for search noise.
// resign_settled also needs every point's ownership within this of -1, 0 or 1: the network sees nothing left
// to decide (the user's rule, 2026-12-06, after a 19x19 game resigned at move 54 with the board still open).
constexpr float kSettledOwnership = 0.1f;

// SIGUSR1 asks for the move now: the running genmove search ends and plays its choice so far.
std::atomic<bool> g_play_now{false};
static_assert(std::atomic<bool>::is_always_lock_free, "the signal handler needs a lock-free flag");
void on_play_now(int) { g_play_now.store(true, std::memory_order_relaxed); }

// Analysis is a diagnostic: a failure in it must never cost a move.
template <class Work>
void best_effort(Work&& work) noexcept {
  try {
    work();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "analysis failed: %s\n", e.what());
  } catch (...) {
    std::fputs("analysis failed\n", stderr);
  }
}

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
  if (options_.visits != 0 && options_.visits < 2) {
    throw std::invalid_argument("GTP engine needs at least 2 visits");
  }
  if (!(options_.win_weight >= 0) || !std::isfinite(options_.win_weight)) {
    throw std::invalid_argument("the win weight must be finite and non-negative");
  }
  if (options_.win_weight > 0 && !(backend_.win_scale() > 0)) {
    throw std::invalid_argument("a positive win weight needs a network with a win head");
  }
  if (options_.win_weight > 0 && (n_ != backend_.win_board_size() ||
                                  (!backend_.win_any_komi() && komi_ != backend_.win_komi()))) {
    throw std::invalid_argument("this win head is validated only for size " +
                                std::to_string(backend_.win_board_size()) + " and komi " +
                                format_number(backend_.win_komi()));
  }
  struct sigaction play_now {};
  play_now.sa_handler = on_play_now;
  play_now.sa_flags = SA_RESTART;  // Reading the next command goes on undisturbed.
  sigemptyset(&play_now.sa_mask);
  sigaction(SIGUSR1, &play_now, nullptr);
    options_.parallel.track_analysis = !options_.analysis_dir.empty() || options_.send_analysis;
  if (!options_.analysis_dir.empty()) log_ = std::make_unique<AnalysisLog>(options_.analysis_dir);
  reset(n_);
}

Engine::~Engine() {
  stop_pondering();
  stop_monitor();
}

bool Engine::knows_command(const std::string& name) const {
  if (name == "cgos-genmove_analyze") return options_.send_analysis;
  return std::find(std::begin(kCommands), std::end(kCommands), name) != std::end(kCommands);
}

void Engine::write_log_header() {
  if (!log_ || log_header_written_) return;
  log_->add(log_header_json(n_, komi_, options_.win_weight, opponent_name_, opponent_rating_));
  log_header_written_ = true;
}

void Engine::log_analysis(const search::SearchAnalysis& analysis, const char* kind, bool final,
                          double seconds, double clock, int ply, go::Color to_move) {
  if (!log_ || analysis.visits == 0) return;
  AnalysisContext context;
  context.ply = ply;
  context.to_move = to_move;
  context.kind = kind;
  context.final = final;
  context.seconds = seconds;
  context.clock = clock;
  log_->add(log_analysis_json(analysis, context, komi_, n_));
}

void Engine::start_monitor(const char* kind) {
  if (!log_) return;
  best_effort([&] { write_log_header(); });
  {
    std::lock_guard<std::mutex> lock(monitor_mutex_);
    monitor_stop_ = false;
  }
  const int ply = game_.move_count();
  const go::Color to_move = game_.to_move();
  const auto started = std::chrono::steady_clock::now();
  best_effort([&] {
    monitor_thread_ = std::thread([this, kind, ply, to_move, started] {
      std::unique_lock<std::mutex> lock(monitor_mutex_);
      while (!monitor_wake_.wait_for(lock, std::chrono::milliseconds(options_.monitor_ms),
                                     [this] { return monitor_stop_; })) {
        lock.unlock();
        best_effort([&] {
          const double seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
          log_analysis(search_->analyze(kAnalysisMoves), kind, false, seconds, -1, ply, to_move);
        });
        lock.lock();
      }
    });
  });
}

void Engine::stop_monitor() {
  if (!monitor_thread_.joinable()) return;
  {
    std::lock_guard<std::mutex> lock(monitor_mutex_);
    monitor_stop_ = true;
  }
  monitor_wake_.notify_all();
  monitor_thread_.join();
}

void Engine::start_pondering(bool requested) {
  // dimwit-analyze asks for it whatever the options: a search of the position, reported by the monitor.
  if (game_.is_over()) return;
  if (!requested) {
    if (!options_.ponder || options_.visits != 0) return;
    if (initial_clock_.seconds <= 0 && options_.move_seconds <= 0) return;
  }
  ponder_stop_.store(false);
  ponder_started_ = std::chrono::steady_clock::now();
  start_monitor("ponder");
  try {
    ponder_thread_ = std::thread([this] {
      try {
        search::SearchLimits limits{search::SearchLimits::kNoVisitLimit, kMaxPonderSeconds};
        limits.ponder_stop = &ponder_stop_;
        search_->run(limits);
      } catch (const std::exception& e) {
        // The search has reset its tree. A lasting failure will surface on the next move.
        std::fprintf(stderr, "pondering failed: %s\n", e.what());
      }
      // The search may end on its own, with no command coming: there is nothing more to record.
      {
        std::lock_guard<std::mutex> lock(monitor_mutex_);
        monitor_stop_ = true;
      }
      monitor_wake_.notify_all();
    });
  } catch (const std::system_error& e) {
    stop_monitor();
    std::fprintf(stderr, "could not start pondering: %s\n", e.what());
  }
}

void Engine::stop_pondering() {
  if (!ponder_thread_.joinable()) return;
  ponder_stop_.store(true);
  stop_monitor();
  ponder_thread_.join();
  if (log_) {
    best_effort([&] {
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - ponder_started_).count();
      log_analysis(search_->analyze(kAnalysisMoves), "ponder", true, seconds, -1, game_.move_count(),
                   game_.to_move());
    });
  }
  const search::SearchStats& stats = search_->last_stats();
  if (options_.verbose && stats.seconds > 0) {
    std::fprintf(stderr, "ponder: %d visits (%ld new), %.2fs, %.0f evals/s, tree %.0f MB%s\n",
                 search_->root_visits(), stats.evaluations + stats.terminal_visits, stats.seconds,
                 stats.evaluations / stats.seconds,
                 static_cast<double>(search_->tree_bytes()) / (1 << 20),
                 stats.tree_full ? ", tree full" : "");
  }
}

search::Utility Engine::utility() const {
  search::Utility u{options_.win_weight, backend_.win_scale(), komi_};
  if (options_.human_scoring) {
    u.dead = dead_;
    u.pass_bonus = kHumanPassBonus;
  }
  return u;
}

std::shared_ptr<go::PointMask> Engine::judged_dead() const { return judged_dead(black_ownership()); }

std::shared_ptr<go::PointMask> Engine::judged_dead(const std::vector<float>& ownership) const {
  auto mask = std::make_shared<go::PointMask>();
  mask->fill(0);
  const go::Board& board = game_.board();
  for (int y = 0; y < n_; ++y) {
    for (int x = 0; x < n_; ++x) {
      const go::Point p = go::make_point(x, y);
      const go::Color c = board.color(p);
      if (c == go::kEmpty || board.chain_head(p) != p || !chain_is_dead(ownership, p)) continue;
      go::Point s = p;
      do {
        (*mask)[s] = c;
        s = board.next_in_chain(s);
      } while (s != p);
    }
  }
  return mask;
}

bool Engine::settled_and_lost(go::Point move) const {
  // Decided: the network is sure of every point, as owned by one side or by neither. Without this, an open board
  // scores near zero if both passed now, and a mover behind by more than komi would find that worth more than playing.
  const std::vector<float> ownership = black_ownership();
  for (const float o : ownership) {
    const float a = std::fabs(o);
    if (a > kSettledOwnership && a < 1.0f - kSettledOwnership) return false;
  }
  // Scored as people would, without the pass bonus: the margin the game would end with if both passed now.
  search::Utility u{options_.win_weight, backend_.win_scale(), komi_};
  u.dead = judged_dead(ownership);
  const go::Color mover = game_.to_move();
  const double black = game_.final_score(u.dead.get());
  const double after_komi = (mover == go::kBlack ? black : -black) - u.komi_for(mover);
  if (!(after_komi < 0)) return false;
  // Settled: no move is worth more than ending now (within half a point, as the search's mean is noisy).
  // The tolerance is in points of margin; the utility weighs a point C / (K + C) when it values wins.
  const double tolerance = u.value(kSettledTolerance, 0.0) - u.value(0.0, 0.0);
  return !(u.terminal(game_, 0) < search_->move_value(move) - tolerance);
}

void Engine::update_dead_stones() {
  auto mask = judged_dead();
  if (dead_ && *dead_ == *mask) return;
  dead_ = std::move(mask);
  search_->set_utility(utility());
  search_->set_root(game_);
}

Engine::Reply Engine::cmd_human_scoring(const std::vector<std::string>& args) {
  if (args.size() != 1 || (args[0] != "on" && args[0] != "off")) return {false, "syntax error"};
  const bool on = args[0] == "on";
  if (on != options_.human_scoring) {
    options_.human_scoring = on;
    dead_.reset();
    search_->set_utility(utility());
    search_->set_root(game_);
  }
  return {true, ""};
}

void Engine::reset(int n) {
  if (!search_ || n != n_) {
    search::ParallelConfig config = options_.parallel;
    config.seed = options_.seed;
    // Built before the old search is released, so a failure leaves the engine usable.
    auto replacement = std::make_unique<search::ParallelSearch>(options_.search, config, n, backend_);
    replacement->set_utility(utility());
    search_ = std::move(replacement);
  }
  n_ = n;
  game_ = go::Game(n, 0.0);
  history_.clear();
  clocks_.fill(initial_clock_);
  lag_.fill(LagMeter{});
  low_streak_.fill(0);
  search_->set_root(game_);
  if (log_) {
    best_effort([&] { log_->new_game(); });
    log_header_written_ = false;
  }
}

void Engine::rebuild() {
  game_ = go::Game(n_, 0.0);
  for (const auto& [color, move] : history_) {
    game_.set_to_move(color);
    if (!game_.play(move)) throw std::logic_error("GTP history contains an illegal move");
  }
  search_->set_root(game_);
}

bool Engine::apply(go::Color color, go::Point move, go::Color clock_owner) {
  if (game_.is_over()) return move == go::kPass;  // Extra passes after the end are harmless.
  const bool in_turn = color == game_.to_move();
  go::Game next = game_;
  next.set_to_move(color);
  if (!next.play(move)) return false;
  game_ = std::move(next);
  history_.emplace_back(color, move);
  if (log_) {
    best_effort([&] {
      write_log_header();
      log_->add(log_move_json(game_, color, move, n_));
      if (game_.is_over()) {
        const std::string result = cmd_final_score().text;
        log_->add(log_result_json(result == "0" ? "Draw" : result));
      }
    });
  }
  if (in_turn) {
    // Copying a large kept subtree is search work, so it must not be mistaken for lag.
    const auto started = std::chrono::steady_clock::now();
    search_->advance(move);
    LagMeter& meter = lag_[clock_owner];
    if (meter.first_left >= 0) {
      meter.spent += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }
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

  stop_pondering();
  const std::vector<std::string> args(tokens.begin() + static_cast<std::ptrdiff_t>(start) + 1,
                                      tokens.end());
  Reply reply{false, ""};
  try {
    reply = dispatch(tokens[start], args);
  } catch (const std::exception& e) {
    reply = {false, std::string("internal error: ") + e.what()};
  }
  if (reply.ok && (tokens[start] == "genmove" || tokens[start] == "cgos-genmove_analyze")) {
    start_pondering();
  } else if (reply.ok && tokens[start] == "dimwit-analyze") {
    start_pondering(true);  // Until the next command, which stops it.
  }
  return (reply.ok ? "=" : "?") + id + " " + reply.text + "\n\n";
}

Engine::Reply Engine::dispatch(const std::string& command, const std::vector<std::string>& args) {
  if (command == "protocol_version") return {true, "2"};
  if (command == "name") return {true, "dimwit"};
  if (command == "version") return {true, "0.1"};
  if (command == "known_command") {
    if (args.size() != 1) return {false, "syntax error"};
    return {true, knows_command(args[0]) ? "true" : "false"};
  }
  if (command == "list_commands") {
    std::string out;
    for (const char* name : kCommands) {
      if (!out.empty()) out += '\n';
      out += name;
    }
    if (options_.send_analysis) out += "\ncgos-genmove_analyze";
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
  if (command == "cgos-genmove_analyze" && options_.send_analysis) return cmd_genmove(args, true, true);
  if (command == "undo") return cmd_undo();
  if (command == "showboard") return {true, board_text()};
  if (command == "final_score") return cmd_final_score();
  if (command == "final_status") return cmd_final_status(args);
  if (command == "final_status_list") return cmd_final_status_list(args);
  if (command == "dimwit-human_scoring") return cmd_human_scoring(args);
  if (command == "dimwit-analyze") {  // Searches the position until the next command; needs --analysis-dir.
    if (!log_) return {false, "dimwit-analyze needs --analysis-dir"};
    return {true, ""};
  }
  if (command == "time_settings") return cmd_time_settings(args);
  if (command == "time_left") return cmd_time_left(args);
  if (command == "cgos-gameover") {  // Being a command, it also ends pondering.
    if (log_ && log_header_written_ && !args.empty()) {
      best_effort([&] { log_->add(log_result_json(args[0])); });
    }
    return {true, ""};
  }
  if (command == "cgos-opponent_name") {
    opponent_name_ = args.empty() ? "" : args[0];
    return {true, ""};
  }
  if (command == "cgos-opponent_rating") {
    opponent_rating_ = args.empty() ? "" : args[0];
    return {true, ""};
  }
  return {false, "unknown command"};
}

Engine::Reply Engine::cmd_boardsize(const std::vector<std::string>& args) {
  if (args.size() != 1 || !all_digits(args[0]) || args[0].size() > 3) {
    return {false, "syntax error"};
  }
  const int n = std::stoi(args[0]);
  if (n < 2 || n > go::kMaxSize) return {false, "unacceptable size"};
  if (options_.win_weight > 0 && n != backend_.win_board_size()) return {false, "unacceptable size"};
  reset(n);
  return {true, ""};
}

Engine::Reply Engine::cmd_komi(const std::vector<std::string>& args) {
  if (args.size() != 1) return {false, "syntax error"};
  try {
    size_t used = 0;
    const double value = std::stod(args[0], &used);
    if (used != args[0].size() || !std::isfinite(value)) return {false, "syntax error"};
    // Komi decides who wins, and a scalar win head is valid at only one value.
    if (options_.win_weight > 0 && !backend_.win_any_komi() && value != backend_.win_komi()) {
      return {false, "unacceptable komi"};
    }
    const bool changed = value != komi_;
    komi_ = value;
    if (changed && options_.win_weight > 0) {  // Values in the tree assumed the old komi.
      search_->set_utility(utility());
      search_->set_root(game_);
    }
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
  // The server starts our clock when it sends the opponent's move.
  if (!apply(*color, *vertex, go::opposite(*color))) return {false, "illegal move"};
  return {true, ""};
}

Engine::Reply Engine::cmd_genmove(const std::vector<std::string>& args, bool commit, bool with_analysis) {
  if (args.size() != 1) return {false, "syntax error"};
  const auto color = parse_color(args[0]);
  if (!color) return {false, "syntax error"};
  if (game_.is_over()) return {true, with_analysis ? "\n{}\nplay pass" : "pass"};

  const go::Color previous = game_.to_move();
  if (*color != previous) {
    game_.set_to_move(*color);
    search_->set_root(game_);
  }

  const auto started = std::chrono::steady_clock::now();
  try {
    if (options_.human_scoring) update_dead_stones();
    double pass_bonus = 0, pass_prior = 0;
    if (options_.human_scoring && options_.settled_pass_bonus > 0) {
      int unsettled = 0;
      for (const float o : black_ownership()) {
        const float a = std::fabs(o);
        if (a > kSettledOwnership && a < 1.0f - kSettledOwnership) ++unsettled;
      }
      const bool settled = unsettled == 0;
      if (options_.verbose) std::fprintf(stderr, "settled pass bonus: %d unsettled points\n", unsettled);
      if (settled) {
        const search::Utility u = utility();
        pass_bonus = u.value(options_.settled_pass_bonus, 0.0) - u.value(0.0, 0.0);
        pass_prior = options_.settled_pass_prior;
      }
    }
    search_->set_root_pass_bonus(pass_bonus, pass_prior);
    const TimeBudget budget = time_budget(*color);
    int visits = options_.visits;
    if (visits == 0) {
      visits = std::isfinite(budget.seconds) ? search::SearchLimits::kNoVisitLimit : kVisitsWithoutClock;
    }
    if (commit) start_monitor("search");
    search::SearchLimits limits{visits, budget.seconds, budget.extended_seconds};
    g_play_now.store(false, std::memory_order_relaxed);
    limits.interrupt = &g_play_now;
    search_->run(limits);
    search_->set_root_pass_bonus(0);  // Not for pondering on the opponent's move.
    stop_monitor();
  } catch (...) {
    search_->set_root_pass_bonus(0);
    stop_monitor();
    if (*color != previous) {
      game_.set_to_move(previous);
      search_->set_root(game_);
    }
    throw;
  }
  go::Point move = search_->choose_move();
  // Human scoring: after the opponent's pass, end the game when that is worth at least the
  // searched move. Ending is exact (the dead stones removed, plus the pass bonus), and the search
  // rarely visits a pass the policy learned never to play with dead stones on the board.
  if (options_.human_scoring && game_.previous_was_pass() && move != go::kPass) {
    const double chosen = search_->move_value(move);
    if (!(utility().terminal(game_, +1) < chosen)) move = go::kPass;
  }
  bool resign = false;
  if (options_.resign_settled) best_effort([&] { resign = settled_and_lost(move); });
  search::SearchAnalysis analysis;
  if (options_.parallel.track_analysis) best_effort([&] { analysis = search_->analyze(kAnalysisMoves); });
  if (options_.resign_below > 0 && analysis.has_win && analysis.visits > 0) {
    const double win = (*color == go::kBlack ? analysis.win_black : -analysis.win_black);
    const double probability = (win + 1) / 2;
    low_streak_[*color] = probability < options_.resign_below ? low_streak_[*color] + 1 : 0;
    if (low_streak_[*color] >= options_.resign_moves) resign = true;
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  if (lag_[*color].first_left >= 0) {
    lag_[*color].spent += seconds;
    ++lag_[*color].moves;
  }
  if (options_.verbose) {
    const search::SearchStats& stats = search_->last_stats();
    // The search's utility counts raw area (komi only enters through the win term). Shown with komi applied, so
    // that 0 means an even game: the utility is linear in the margin, so this is a constant shift.
    const search::Utility u = utility();
    const double komi_shift = u.value(-u.komi_for(*color), 0.0) - u.value(0.0, 0.0);
    std::fprintf(stderr, "%s %s: %d visits (%ld new), value for mover %+.1f, %.2fs, "
                 "%.0f evals/s, mean batch %.1f, tree %.0f MB%s%s%s\n",
                 *color == go::kBlack ? "B" : "W", format_vertex(move, n_).c_str(),
                 search_->root_visits(), stats.evaluations + stats.terminal_visits,
                 search_->root_value() + komi_shift, seconds, stats.evaluations / std::max(seconds, 1e-9),
                 stats.batches ? static_cast<double>(stats.evaluations) / stats.batches : 0.0,
                 static_cast<double>(search_->tree_bytes()) / (1 << 20),
                 // Searches nearly always stop early, so only the exception is worth a note.
                 options_.parallel.early_stop && !stats.early_stopped ? ", full budget" : "",
                 stats.tree_full ? ", tree full" : "", stats.extended ? ", extended" : "");
  }

  std::string text = resign ? "resign" : format_vertex(move, n_);
  if (with_analysis) {
    std::string json = "{}";
    best_effort([&] { json = cgos_analysis_json(analysis, *color, komi_, n_); });
    text = "\n" + json + "\nplay " + text;
  }
  if (commit) {
    if (log_) {
      best_effort([&] {
        write_log_header();
        log_analysis(analysis, "search", true, seconds, clocks_[*color].seconds, game_.move_count(), *color);
      });
    }
    if (resign) {
      if (options_.verbose) {
        std::fprintf(stderr, "%s resigns: %s\n", *color == go::kBlack ? "B" : "W",
                     low_streak_[*color] >= options_.resign_moves && options_.resign_below > 0
                         ? "its win probability stayed low" : "the game is settled and lost");
      }
      return {true, text};
    }
    if (!apply(*color, move, *color)) throw std::logic_error("search chose an illegal move");
    charge_clock(*color, std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
  } else if (*color != previous) {
    game_.set_to_move(previous);
    search_->set_root(game_);
  }
  return {true, text};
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

// Not every controller sends time_left, so the clock runs down on its own. A later time_left
// replaces this estimate.
void Engine::charge_clock(go::Color color, double seconds) {
  Clock& clock = clocks_[color];
  if (clock.seconds < 0) return;
  clock.seconds = std::max(0.0, clock.seconds - seconds);  // Negative would mean no limit.
  if (clock.stones > 0 && --clock.stones == 0 && initial_clock_.stones > 0) clock = initial_clock_;
}

Engine::TimeBudget Engine::time_budget(go::Color color) const {
  if (options_.move_seconds > 0) return {options_.move_seconds, options_.move_seconds};
  const Clock& clock = clocks_[color];
  if (clock.seconds < 0) {
    const double unlimited = std::numeric_limits<double>::infinity();
    return {unlimited, unlimited};
  }
  const LagMeter& meter = lag_[color];
  double lag = 0;
  if (meter.moves >= kMinLagSamples) {
    lag = std::max(0.0, (meter.first_left - clock.seconds - meter.spent) / meter.moves);
  }
  const double scale = std::max(1.0, n_ * n_ / kReferenceArea);
  const double own_moves = game_.move_count() / 2.0;
  const double usable = clock.seconds - options_.clock_reserve_seconds -
                        lag * std::max(0.0, kLagHorizonMoves * scale - own_moves);
  if (usable <= 0) return {0, 0};
  if (clock.stones > 0) return {usable / clock.stones, usable / clock.stones};
  const double seconds = usable / (options_.moves_to_plan * scale);
  return {seconds, std::min(usable, seconds * options_.unsettled_extension)};
}

Engine::Reply Engine::cmd_undo() {
  if (history_.empty()) return {false, "cannot undo"};
  history_.pop_back();
  rebuild();
  if (log_ && log_header_written_) best_effort([&] { log_->add(log_undo_json(game_.move_count())); });
  return {true, ""};
}

Engine::Reply Engine::cmd_final_score() const {
  const double margin = game_.board().area_score() - komi_;
  if (margin == 0) return {true, "0"};
  return {true, (margin > 0 ? "B+" : "W+") + format_number(std::fabs(margin))};
}

std::vector<float> Engine::black_ownership() const {
  const int area = n_ * n_;
  const auto lane = backend_.create_lane(n_, nn::kNumSymmetries);
  const nn::Symmetries symmetries(n_);
  go::PointMask ko;
  game_.superko_mask(ko);
  for (int s = 0; s < nn::kNumSymmetries; ++s) {
    nn::encode_raw(game_, ko, symmetries.get(s), lane->spatial(s), lane->global(s),
                   backend_.ladder_inputs());
  }
  lane->forward(nn::kNumSymmetries);
  const float sign = game_.to_move() == go::kBlack ? 1.0f : -1.0f;
  std::vector<float> ownership(area, 0.0f);
  for (int s = 0; s < nn::kNumSymmetries; ++s) {
    const float* logits = lane->ownership(s);
    if (logits == nullptr) throw std::runtime_error("the network gave no ownership");
    const uint16_t* map = symmetries.get(s);
    for (int i = 0; i < area; ++i) ownership[i] += sign * std::tanh(logits[map[i]]) / nn::kNumSymmetries;
  }
  return ownership;
}

bool Engine::chain_is_dead(const std::vector<float>& ownership, go::Point head) const {
  const go::Board& board = game_.board();
  const float sign = board.color(head) == go::kBlack ? 1.0f : -1.0f;
  float total = 0;
  go::Point stone = head;
  do {
    total += sign * ownership[go::point_index(stone, n_)];
    stone = board.next_in_chain(stone);
  } while (stone != head);
  return total < 0;
}

// Reports the network's judgment for display. final_score stays strict Tromp-Taylor.
Engine::Reply Engine::cmd_final_status(const std::vector<std::string>& args) const {
  if (args.empty() || args.size() > 2) return {false, "syntax error"};  // GNU Go allows a seed.
  const auto vertex = parse_vertex(args[0], n_);
  if (!vertex || *vertex == go::kPass) return {false, "syntax error"};
  const std::vector<float> ownership = black_ownership();
  const go::Board& board = game_.board();
  if (board.color(*vertex) != go::kEmpty) {
    return {true, chain_is_dead(ownership, board.chain_head(*vertex)) ? "dead" : "alive"};
  }
  const float owner = ownership[go::point_index(*vertex, n_)];
  return {true, owner >= kTerritoryOwnership    ? "black_territory"
                : owner <= -kTerritoryOwnership ? "white_territory"
                                                : "dame"};
}

Engine::Reply Engine::cmd_final_status_list(const std::vector<std::string>& args) const {
  if (args.size() != 1) return {false, "syntax error"};
  const std::string status = lower(args[0]);
  if (status == "seki") return {true, ""};  // Seki stones survive, so the head calls them alive.
  if (status != "alive" && status != "dead") return {false, "syntax error"};

  const std::vector<float> ownership = black_ownership();
  std::string out;
  const go::Board& board = game_.board();
  for (int y = 0; y < n_; ++y) {
    for (int x = 0; x < n_; ++x) {
      const go::Point p = go::make_point(x, y);
      if (board.color(p) == go::kEmpty || board.chain_head(p) != p) continue;
      if (chain_is_dead(ownership, p) != (status == "dead")) continue;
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
