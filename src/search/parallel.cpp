#include "search/parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "nn/features.h"

namespace search {
namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kNoEdge = std::numeric_limits<uint32_t>::max();
constexpr int kMinVisitsForRate = 128;  // Before this, a clocked search cannot estimate its speed.
// A GPU that has been idle takes about this long to approach full speed, so the speed
// measured over a shorter time is too low.
constexpr double kMinSecondsForRate = 0.1;
constexpr int kStopCheckEvery = 8;  // Finished visits between checks of the stopping conditions.
constexpr size_t kMaxPvMoves = 16;  // Longest expected line that analyze() reports.

// Grow-only storage whose elements never move, so readers need no lock.
template <class T>
class Pool {
  static constexpr uint32_t kChunkBits = 16;
  static constexpr uint32_t kChunkSize = 1u << kChunkBits;
  static constexpr uint32_t kMask = kChunkSize - 1;
  static constexpr uint32_t kMaxChunks = 1u << 14;

 public:
  static constexpr uint64_t kCapacity = uint64_t{kMaxChunks} << kChunkBits;

  Pool() : table_(new std::atomic<T*>[kMaxChunks]()) {}
  ~Pool() {
    for (uint32_t i = 0; i < kMaxChunks; ++i) delete[] table_[i].load(std::memory_order_relaxed);
    for (T* chunk : free_) delete[] chunk;
  }
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  // Returns the first index of `count` contiguous elements.
  uint32_t allocate(uint32_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint32_t first = next_.load(std::memory_order_relaxed);
    if ((first & kMask) + count > kChunkSize) first = (first | kMask) + 1;
    const uint32_t chunk = first >> kChunkBits;
    if (chunk >= kMaxChunks) throw std::runtime_error("search tree is out of capacity");
    if (table_[chunk].load(std::memory_order_relaxed) == nullptr) {
      T* storage;
      if (free_.empty()) {
        storage = new T[kChunkSize]();
      } else {
        storage = free_.back();  // Stale contents: callers initialize before publishing.
        free_.pop_back();
      }
      table_[chunk].store(storage, std::memory_order_release);
    }
    next_.store(first + count, std::memory_order_relaxed);
    return first;
  }

  T& operator[](uint32_t i) { return table_[i >> kChunkBits].load(std::memory_order_acquire)[i & kMask]; }
  const T& operator[](uint32_t i) const {
    return table_[i >> kChunkBits].load(std::memory_order_acquire)[i & kMask];
  }

  uint32_t size() const { return next_.load(std::memory_order_relaxed); }
  uint64_t reserved_bytes() const {
    uint64_t chunks = free_.size();
    for (uint32_t i = 0; i < kMaxChunks && table_[i].load(std::memory_order_relaxed) != nullptr; ++i) {
      ++chunks;
    }
    return chunks * kChunkSize * sizeof(T);
  }

  // The rest are only safe while no other thread is using the pool.
  void clear() {
    for (uint32_t i = 0; i < kMaxChunks; ++i) {
      T* chunk = table_[i].load(std::memory_order_relaxed);
      if (chunk == nullptr) break;  // Chunks are always used in order.
      free_.push_back(chunk);
      table_[i].store(nullptr, std::memory_order_relaxed);
    }
    next_.store(0, std::memory_order_relaxed);
  }
  void take_free_chunks(Pool& other) {
    free_.insert(free_.end(), other.free_.begin(), other.free_.end());
    other.free_.clear();
  }
  void swap(Pool& other) {
    table_.swap(other.table_);
    free_.swap(other.free_);
    const uint32_t mine = next_.load(std::memory_order_relaxed);
    next_.store(other.next_.load(std::memory_order_relaxed), std::memory_order_relaxed);
    other.next_.store(mine, std::memory_order_relaxed);
  }

 private:
  std::unique_ptr<std::atomic<T*>[]> table_;
  std::vector<T*> free_;  // Allocated chunks not in use, recycled before allocating more.
  std::mutex mutex_;
  std::atomic<uint32_t> next_{0};
};

// Analysis for each node, numbered as in the node pool: the sum of the Black margins backed
// up through the node, the node's own leaf value for Black (its win prediction when the search
// values wins, else its margin), then the network's ownership of its own position. Its bytes are
// 127 times the owner's sign and confidence, with Black positive.
class AnalysisPool {
  static constexpr uint32_t kChunkBits = 16;
  static constexpr uint32_t kChunkSize = 1u << kChunkBits;
  static constexpr uint32_t kMask = kChunkSize - 1;
  static constexpr uint32_t kMaxChunks = 1u << 14;

 public:
  explicit AnalysisPool(int area)
      : words_(2 + (static_cast<uint32_t>(area) + 7) / 8), table_(new std::atomic<double*>[kMaxChunks]()) {}
  ~AnalysisPool() {
    for (uint32_t i = 0; i < kMaxChunks; ++i) delete[] table_[i].load(std::memory_order_relaxed);
    for (double* chunk : free_) delete[] chunk;
  }
  AnalysisPool(const AnalysisPool&) = delete;
  AnalysisPool& operator=(const AnalysisPool&) = delete;

  uint64_t bytes_per_node() const { return uint64_t{words_} * sizeof(double); }
  double& margin(uint32_t id) { return *slot(id); }
  double margin(uint32_t id) const { return *existing(id); }
  double& value(uint32_t id) { return *(slot(id) + 1); }
  double value(uint32_t id) const { return *(existing(id) + 1); }
  int8_t* owner(uint32_t id) { return reinterpret_cast<int8_t*>(slot(id) + 2); }
  const int8_t* owner(uint32_t id) const { return reinterpret_cast<const int8_t*>(existing(id) + 2); }

  uint64_t reserved_bytes() const {
    uint64_t chunks = free_.size();
    for (uint32_t i = 0; i < kMaxChunks; ++i) chunks += table_[i].load(std::memory_order_relaxed) != nullptr;
    return chunks * kChunkSize * bytes_per_node();
  }

  // The rest are only safe while no other thread is using the pool.
  void clear() {
    for (uint32_t i = 0; i < kMaxChunks; ++i) {
      double* chunk = table_[i].load(std::memory_order_relaxed);
      if (chunk == nullptr) continue;  // Unlike the node pool, chunks are created on first write.
      free_.push_back(chunk);
      table_[i].store(nullptr, std::memory_order_relaxed);
    }
  }
  void take_free_chunks(AnalysisPool& other) {
    free_.insert(free_.end(), other.free_.begin(), other.free_.end());
    other.free_.clear();
  }
  void swap(AnalysisPool& other) {
    table_.swap(other.table_);
    free_.swap(other.free_);
  }

 private:
  double* existing(uint32_t id) const {
    return table_[id >> kChunkBits].load(std::memory_order_acquire) + (id & kMask) * words_;
  }
  double* slot(uint32_t id) {
    const uint32_t index = id >> kChunkBits;
    double* chunk = table_[index].load(std::memory_order_acquire);
    if (chunk == nullptr) {
      std::lock_guard<std::mutex> lock(mutex_);
      chunk = table_[index].load(std::memory_order_relaxed);
      if (chunk == nullptr) {
        if (free_.empty()) {
          chunk = new double[static_cast<size_t>(kChunkSize) * words_]();
        } else {
          chunk = free_.back();  // Stale contents: callers write before reading.
          free_.pop_back();
        }
        table_[index].store(chunk, std::memory_order_release);
      }
    }
    return chunk + (id & kMask) * words_;
  }

  uint32_t words_;
  std::unique_ptr<std::atomic<double*>[]> table_;
  std::vector<double*> free_;
  std::mutex mutex_;
};

// A node's first_edge, num_edges, terminal and net_value are written once, by the
// thread that owns its first evaluation, before the release store that makes
// visits nonzero. Readers acquire visits first.
struct Node {
  std::atomic<double> q{0};   // Mean value for the player to move at this node.
  std::atomic<double> m2{0};  // Sum of squared deviations from q.
  std::atomic<uint32_t> visits{0};
  std::atomic<uint32_t> pending{0};  // Descents currently reserved through this node.
  uint32_t first_edge = 0;
  uint16_t num_edges = 0;
  bool terminal = false;
  float net_value = 0;

  void reset() {
    q.store(0, std::memory_order_relaxed);
    m2.store(0, std::memory_order_relaxed);
    visits.store(0, std::memory_order_relaxed);
    pending.store(0, std::memory_order_relaxed);
    first_edge = 0;
    num_edges = 0;
    terminal = false;
    net_value = 0;
  }

  void copy_from(const Node& o) {
    q.store(o.q.load(std::memory_order_relaxed), std::memory_order_relaxed);
    m2.store(o.m2.load(std::memory_order_relaxed), std::memory_order_relaxed);
    visits.store(o.visits.load(std::memory_order_relaxed), std::memory_order_relaxed);
    pending.store(0, std::memory_order_relaxed);
    first_edge = o.first_edge;
    num_edges = o.num_edges;
    terminal = o.terminal;
    net_value = o.net_value;
  }
};

struct Edge {
  std::atomic<uint32_t> child{0};  // 0 means unclaimed: the root is never a child.
  float prior = 0;
  go::Point move = go::kPass;
};

struct Request {
  std::vector<int16_t> raw;
  float global[nn::kNumGlobal] = {};
  std::vector<float> policy;
  std::vector<float> ownership;  // Filled only when the search keeps analysis.
  float score = 0;
  float win = 0;
  float komi_for_mover = 0;
  // Right after a pass, the utility of ending the game by passing now: a floor on the value.
  float pass_value = -std::numeric_limits<float>::infinity();
  go::Color mover = go::kBlack;
  std::vector<go::Point> legal;
  std::vector<uint32_t> path;
  const uint16_t* symmetry = nullptr;
};

struct Worker {
  Worker(int n, uint64_t seed) : game(n, 0.0), rng(seed) {}

  go::Game game;
  std::mt19937_64 rng;
  std::vector<uint32_t> path;
  std::vector<go::Point> moves;
  std::vector<float> priors;
  std::vector<std::vector<uint32_t>> collisions;  // Paths holding a virtual visit.
  go::PointMask superko{};
  uint32_t spare_node = 0;
};

enum class Descent { kLeaf, kTerminal, kCollision, kBlocked };

}  // namespace

struct ParallelSearch::Impl {
  Impl(const Params& p, const ParallelConfig& c, int board_size, InferenceBackend& b)
      : params(p),
        cfg(c),
        n(board_size),
        area(board_size * board_size),
        root_sigma_prior(board_size / 3.0),
        symmetries(board_size),
        root_game(board_size, 0.0),
        analysis(board_size * board_size),
        spare_analysis(board_size * board_size),
        ladder_inputs(b.ladder_inputs()) {
    if (cfg.threads < 1 || cfg.inflight < 1 || cfg.batch < 1 || cfg.lanes < 1 ||
        cfg.batch_wait_ms < 0 || cfg.max_tree_bytes == 0) {
      throw std::invalid_argument("invalid parallel search configuration");
    }
    for (int i = 0; i < cfg.lanes; ++i) lanes.push_back(b.create_lane(n, cfg.batch));
    requests.resize(cfg.inflight);
    for (Request& r : requests) {
      r.raw.resize(nn::kRawPlanes * area);
      r.policy.resize(area + 1);
      if (cfg.track_analysis) r.ownership.resize(area);
      r.legal.reserve(area);
    }
    reset_tree();
  }

  // ---- Values ----

  bool values_wins() const { return utility.values_wins(); }
  double komi_for(go::Color mover) const { return utility.komi_for(mover); }
  float utility_value(double margin, double win) const { return utility.value(margin, win); }
  float terminal_value(const go::Game& game, int ender) const { return utility.terminal(game, ender); }

  // ---- Tree ----

  void reset_tree() {
    nodes.clear();
    edges.clear();
    nodes[nodes.allocate(1)].reset();
    if (cfg.track_analysis) {
      analysis.clear();
      analysis.margin(0) = 0;
      root_owner_sum.assign(area, 0);
      root_owner_weight = 0;
      root_owner_value_sum.assign(area, 0.0);
      root_value_sum = 0;
    }
  }

  uint64_t tree_bytes() const {
    return uint64_t{nodes.size()} * node_bytes() + uint64_t{edges.size()} * sizeof(Edge);
  }

  uint64_t node_bytes() const {
    return sizeof(Node) + (cfg.track_analysis ? analysis.bytes_per_node() : 0);
  }

  // Leaves room for everything already under way: each open descent can still add a
  // node and that node's edges before the workers notice the tree is full.
  bool tree_is_full() const {
    const uint64_t open = static_cast<uint64_t>(cfg.inflight) + cfg.threads + kStopCheckEvery;
    const uint64_t node_count = uint64_t{nodes.size()} + open;
    const uint64_t edge_count = uint64_t{edges.size()} + open * (area + 1);
    return node_count >= Pool<Node>::kCapacity || edge_count >= Pool<Edge>::kCapacity ||
           node_count * node_bytes() + edge_count * sizeof(Edge) >= tree_limit;
  }

  void compact(uint32_t new_root) {
    // The copy uses recycled chunks first, and the old tree's chunks are recycled after.
    spare_nodes.clear();
    spare_edges.clear();
    spare_nodes.take_free_chunks(nodes);
    spare_edges.take_free_chunks(edges);
    spare_nodes[spare_nodes.allocate(1)].copy_from(nodes[new_root]);
    if (cfg.track_analysis) {
      spare_analysis.clear();
      spare_analysis.take_free_chunks(analysis);
      root_owner_sum.assign(area, 0);
      root_owner_weight = 0;
      root_owner_value_sum.assign(area, 0.0);
      root_value_sum = 0;
      copy_analysis(new_root, 0);
    }
    for (uint32_t i = 0; i < spare_nodes.size(); ++i) {
      const uint32_t old_first = spare_nodes[i].first_edge;
      const uint32_t count = spare_nodes[i].num_edges;
      if (count == 0) continue;
      const uint32_t new_first = spare_edges.allocate(count);
      spare_nodes[i].first_edge = new_first;
      for (uint32_t j = 0; j < count; ++j) {
        const Edge& from = edges[old_first + j];
        Edge& to = spare_edges[new_first + j];
        to.prior = from.prior;
        to.move = from.move;
        uint32_t child = from.child.load(std::memory_order_relaxed);
        if (child != 0) {
          const uint32_t copy = spare_nodes.allocate(1);
          spare_nodes[copy].copy_from(nodes[child]);
          if (cfg.track_analysis) copy_analysis(child, copy);
          child = copy;
        }
        to.child.store(child, std::memory_order_relaxed);
      }
    }
    nodes.swap(spare_nodes);
    edges.swap(spare_edges);
    spare_nodes.clear();
    spare_edges.clear();
    nodes.take_free_chunks(spare_nodes);
    edges.take_free_chunks(spare_edges);
    if (cfg.track_analysis) {
      analysis.swap(spare_analysis);
      spare_analysis.clear();
      analysis.take_free_chunks(spare_analysis);
    }
  }

  // Copies a kept node's analysis and adds it to the new root's ownership average. Each
  // evaluated position counts once, and a finished game once per visit.
  void copy_analysis(uint32_t from, uint32_t to) {
    const Node& node = nodes[from];
    const uint32_t visits = node.visits.load(std::memory_order_relaxed);
    spare_analysis.margin(to) = visits > 0 ? analysis.margin(from) : 0.0;
    if (visits == 0) return;
    const int8_t* owner = analysis.owner(from);
    std::memcpy(spare_analysis.owner(to), owner, area);
    const double v = analysis.value(from);
    spare_analysis.value(to) = v;
    const int64_t weight = node.terminal ? visits : 1;
    int64_t* sum = root_owner_sum.data();
    for (int i = 0; i < area; ++i) sum[i] += weight * owner[i];
    root_owner_weight += weight;
    add_critical(owner, v, static_cast<double>(weight));
  }

  // Chooses the edge with the best PUCT score, counting reservations as visits.
  uint32_t best_edge(const Node& node, double sigma_prior, double& sigma) const {
    const double w0 = params.variance_prior_weight;
    const double visits = node.visits.load(std::memory_order_relaxed);
    const double variance = (w0 * sigma_prior * sigma_prior + node.m2.load(std::memory_order_relaxed)) /
                            (w0 + visits);
    sigma = std::sqrt(variance);
    const double sigma_eff = params.constant_sigma > 0 ? params.constant_sigma
                                                       : std::sqrt(variance + params.sigma_min * params.sigma_min);

    const Edge* run = &edges[node.first_edge];
    double visited_prior = 0;
    for (uint32_t i = 0; i < node.num_edges; ++i) {
      if (run[i].child.load(std::memory_order_relaxed) != 0) visited_prior += run[i].prior;
    }
    const double parent_weight = std::min(1.0, visited_prior * visited_prior);
    const double fpu = parent_weight * node.q.load(std::memory_order_relaxed) +
                       (1 - parent_weight) * node.net_value -
                       params.fpu_reduction * sigma_eff * std::sqrt(visited_prior);
    // The node's pending count includes this descent, which has no child yet.
    const double others = static_cast<double>(node.pending.load(std::memory_order_relaxed)) - 1;
    const double explore =
        (params.exploration + params.exploration_growth * std::log1p(visits / params.exploration_base)) * sigma_eff *
        std::sqrt(visits - 1 + std::max(0.0, others) + 0.01);

    uint32_t best = kNoEdge;
    double best_score = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < node.num_edges; ++i) {
      const Edge& e = run[i];
      // Acquire pairs with the claim, so a recycled node's old statistics are never seen.
      const uint32_t c = e.child.load(std::memory_order_acquire);
      double q = fpu, weight = 0;
      if (c != 0) {
        // A child awaiting its first evaluation keeps competing, at first-play value
        // with its reservations counted. Skipping it would push visits onto moves
        // the sequential search would never try, and their bad values would drag
        // down the mean of every ancestor.
        const Node& child = nodes[c];
        const uint32_t v = child.visits.load(std::memory_order_relaxed);
        if (v > 0) q = -child.q.load(std::memory_order_relaxed);
        weight = static_cast<double>(v) + child.pending.load(std::memory_order_relaxed);
      }
      double prior = e.prior;
      if (e.move == go::kPass && (root_pass_bonus != 0 || root_pass_prior > 0) && &node == &nodes[0]) {
        q += root_pass_bonus;
        prior = std::max(prior, root_pass_prior);
      }
      const double score = q + explore * prior / (1 + weight);
      if (score > best_score) {
        best_score = score;
        best = i;
      }
    }
    return best == kNoEdge ? kNoEdge : node.first_edge + best;
  }

  void unreserve(const std::vector<uint32_t>& path) {
    for (uint32_t id : path) nodes[id].pending.fetch_sub(1, std::memory_order_relaxed);
  }

  Descent descend(Worker& w) {
    w.path.clear();
    w.moves.clear();
    Node& root = nodes[0];
    root.pending.fetch_add(1, std::memory_order_relaxed);
    w.path.push_back(0);
    if (root.visits.load(std::memory_order_acquire) == 0) {
      bool expected = false;
      if (root_claimed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return Descent::kLeaf;
      }
      unreserve(w.path);
      return Descent::kBlocked;
    }

    uint32_t id = 0;
    double sigma_prior = root_sigma_prior;
    while (true) {
      const Node& node = nodes[id];
      if (node.terminal) return Descent::kTerminal;

      double sigma = 0;
      const uint32_t edge_id = best_edge(node, sigma_prior, sigma);
      if (edge_id == kNoEdge) {
        unreserve(w.path);
        return Descent::kBlocked;
      }
      Edge& edge = edges[edge_id];
      uint32_t child = edge.child.load(std::memory_order_acquire);
      if (child == 0) {
        if (w.spare_node == 0) {
          w.spare_node = nodes.allocate(1);
          nodes[w.spare_node].reset();
          if (cfg.track_analysis) analysis.margin(w.spare_node) = 0;
        }
        uint32_t expected = 0;
        if (!edge.child.compare_exchange_strong(expected, w.spare_node, std::memory_order_acq_rel)) {
          continue;  // Another thread claimed it first: choose again.
        }
        child = w.spare_node;
        w.spare_node = 0;
        nodes[child].pending.fetch_add(1, std::memory_order_relaxed);
        w.path.push_back(child);
        w.moves.push_back(edge.move);
        return Descent::kLeaf;
      }
      Node& next = nodes[child];
      if (next.visits.load(std::memory_order_acquire) == 0) {
        // The best move is still being evaluated. Hold a virtual visit on it if
        // allowed, so the next descent sees it as less urgent. Otherwise wait.
        if (collisions_held.load(std::memory_order_relaxed) < cfg.collision_limit) {
          collisions_held.fetch_add(1, std::memory_order_relaxed);
          next.pending.fetch_add(1, std::memory_order_relaxed);
          w.path.push_back(child);
          return Descent::kCollision;
        }
        unreserve(w.path);
        return Descent::kBlocked;
      }
      next.pending.fetch_add(1, std::memory_order_relaxed);
      w.path.push_back(child);
      w.moves.push_back(edge.move);
      if (!params.fixed_sigma_prior) sigma_prior = sigma;
      id = child;
    }
  }

  // Drops the virtual visits whose pending move now has its evaluation.
  void release_collisions(Worker& w) {
    for (size_t i = 0; i < w.collisions.size();) {
      if (nodes[w.collisions[i].back()].visits.load(std::memory_order_acquire) == 0) {
        ++i;
        continue;
      }
      unreserve(w.collisions[i]);
      collisions_held.fetch_sub(1, std::memory_order_relaxed);
      w.collisions[i].swap(w.collisions.back());
      w.collisions.pop_back();
    }
  }

  // Backups are serialized. Selection reads the statistics without a lock.
  // With analysis, owner is the leaf's ownership and margin_black its margin for Black.
  // leaf_value is the leaf's value for Black (analysis.value), for the critical-points map.
  void backup(const std::vector<uint32_t>& path, double value, double margin_black = 0,
              const int8_t* owner = nullptr, double leaf_value = 0) {
    std::lock_guard<std::mutex> lock(backup_mutex);
    if (owner != nullptr) {
      int64_t* sum = root_owner_sum.data();
      for (int i = 0; i < area; ++i) sum[i] += owner[i];
      ++root_owner_weight;
      add_critical(owner, leaf_value, 1.0);
    }
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
      Node& node = nodes[*it];
      if (owner != nullptr) analysis.margin(*it) += margin_black;
      const uint32_t visits = node.visits.load(std::memory_order_relaxed) + 1;
      double q = node.q.load(std::memory_order_relaxed);
      const double delta = value - q;
      q += delta / visits;
      node.q.store(q, std::memory_order_relaxed);
      node.m2.store(node.m2.load(std::memory_order_relaxed) + delta * (value - q),
                    std::memory_order_relaxed);
      node.visits.store(visits, std::memory_order_release);
      node.pending.fetch_sub(1, std::memory_order_relaxed);
      value = -value;
    }
  }

  void expand_and_backup(Worker& w, Request& r) {
    if (!std::isfinite(r.score)) throw std::runtime_error("network returned a non-finite score");
    if (values_wins() && !(r.win >= -1.0f && r.win <= 1.0f)) {
      throw std::runtime_error("network returned an invalid win prediction");
    }
    const int count = static_cast<int>(r.legal.size()) + 1;  // Pass is always legal.
    w.priors.resize(count);
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < count; ++i) {
      const go::Point move = i + 1 < count ? r.legal[i] : go::kPass;
      const int index = go::point_index(move, n);
      const int net_index = (r.symmetry && move != go::kPass) ? r.symmetry[index] : index;
      w.priors[i] = r.policy[net_index];
      if (std::isnan(w.priors[i]) || w.priors[i] == std::numeric_limits<float>::infinity()) {
        throw std::runtime_error("network returned a non-finite policy");
      }
      max_logit = std::max(max_logit, w.priors[i]);
    }
    if (!std::isfinite(max_logit)) throw std::runtime_error("network returned a non-finite policy");
    priors_from_logits(params, w.priors.data(), count);

    const uint32_t first = edges.allocate(count);
    for (int i = 0; i < count; ++i) {
      Edge& e = edges[first + i];
      e.child.store(0, std::memory_order_relaxed);
      e.prior = w.priors[i];
      e.move = i + 1 < count ? r.legal[i] : go::kPass;
    }
    Node& node = nodes[r.path.back()];
    node.first_edge = first;
    node.num_edges = static_cast<uint16_t>(count);
    // After a pass the mover can end the game at its exact result, so that is a floor. Analysis
    // keeps the network's margin and ownership for the node either way.
    const float value = std::max(utility_value(r.score, r.win), r.pass_value);
    node.net_value = value;
    if (!cfg.track_analysis) {
      backup(r.path, value);
      return;
    }
    int8_t* owner = analysis.owner(r.path.back());
    const float sign = r.mover == go::kBlack ? 1.0f : -1.0f;
    for (int i = 0; i < area; ++i) {
      const float logit = r.ownership[r.symmetry ? r.symmetry[i] : i];
      owner[i] = static_cast<int8_t>(std::lrintf(127.0f * sign * std::tanh(logit)));
    }
    // The leaf's value for Black: its win prediction when the search values wins, else its margin.
    const double leaf_value = values_wins() ? sign * r.win : sign * r.score;
    analysis.value(r.path.back()) = leaf_value;
    backup(r.path, value, sign * r.score, owner, leaf_value);
  }

  // Sums for the critical-points map: each evaluated position (a finished game once per visit)
  // adds weight * owner * value and weight * value.
  void add_critical(const int8_t* owner, double v, double weight) {
    double* sum = root_owner_value_sum.data();
    for (int i = 0; i < area; ++i) sum[i] += weight * owner[i] * v;
    root_value_sum += weight * v;
  }

  // The mean ownership over a subtree, weighted as the root's: each evaluated position once, a finished
  // game once per visit. Called with backup_mutex held, so every visited node is fully expanded.
  std::vector<float> subtree_ownership(uint32_t top) const {
    std::vector<int64_t> sum(area, 0);
    int64_t weight = 0;
    std::vector<uint32_t> stack{top};
    while (!stack.empty()) {
      const uint32_t id = stack.back();
      stack.pop_back();
      const Node& node = nodes[id];
      const uint32_t visits = node.visits.load(std::memory_order_acquire);
      if (visits == 0) continue;
      const int8_t* owner = analysis.owner(id);
      const int64_t w = node.terminal ? visits : 1;
      for (int i = 0; i < area; ++i) sum[i] += w * owner[i];
      weight += w;
      if (node.terminal) continue;
      for (uint32_t i = 0; i < node.num_edges; ++i) {
        const uint32_t c = edges[node.first_edge + i].child.load(std::memory_order_acquire);
        if (c != 0) stack.push_back(c);
      }
    }
    std::vector<float> out(area, 0.0f);
    if (weight > 0) {
      for (int i = 0; i < area; ++i) out[i] = static_cast<float>(static_cast<double>(sum[i]) / (127.0 * weight));
    }
    return out;
  }

  // A further visit to a finished game.
  void backup_terminal(const std::vector<uint32_t>& path) {
    const uint32_t id = path.back();
    const double value = nodes[id].net_value;
    if (!cfg.track_analysis) {
      backup(path, value);
      return;
    }
    const int8_t* owner = analysis.owner(id);
    int total = 0;
    for (int i = 0; i < area; ++i) total += owner[i];
    backup(path, value, total / 127.0, owner, analysis.value(id));
  }

  // The first visit to a finished game.
  void finish_leaf(const std::vector<uint32_t>& path, const go::Game& game) {
    const uint32_t id = path.back();
    Node& leaf = nodes[id];
    leaf.terminal = true;
    leaf.net_value = terminal_value(game, -1);  // The previous player's pass ended it.
    if (!cfg.track_analysis) {
      backup(path, leaf.net_value);
      return;
    }
    std::array<int8_t, go::kNumPoints> final_owner;
    const int margin = game.board().area_score(&final_owner, utility.dead.get());
    int8_t* owner = analysis.owner(id);
    for (int y = 0; y < n; ++y) {
      for (int x = 0; x < n; ++x) {
        owner[y * n + x] = static_cast<int8_t>(127 * final_owner[go::make_point(x, y)]);
      }
    }
    // Exact: who won (after komi) when the search values wins, else the margin.
    const double after_komi = margin - utility.komi_for(go::kBlack);
    const double leaf_value = values_wins() ? (after_komi > 0 ? 1.0 : after_komi < 0 ? -1.0 : 0.0) : margin;
    analysis.value(id) = leaf_value;
    backup(path, leaf.net_value, margin, owner, leaf_value);
  }

  // The win prediction averaged over a node's subtree, recovered from its mean utility
  // (margin + K * win) * C / (K + C) and its mean margin.
  double win_black(uint32_t id, go::Color mover) const {
    const Node& node = nodes[id];
    const double visits = node.visits.load(std::memory_order_acquire);
    const double sign = mover == go::kBlack ? 1.0 : -1.0;
    const double k = utility.win_weight, c = utility.scale;
    const double margin = sign * analysis.margin(id) / visits;
    const double win = (node.q.load(std::memory_order_relaxed) * (k + c) / c - margin) / k;
    return sign * std::clamp(win, -1.0, 1.0);
  }

  SearchAnalysis analyze(int max_moves) const {
    if (!cfg.track_analysis) throw std::logic_error("ParallelSearch::analyze needs track_analysis");
    std::lock_guard<std::mutex> lock(backup_mutex);  // Holds the statistics still for a moment.
    SearchAnalysis out;
    const Node& root = nodes[0];
    out.visits = static_cast<int>(root.visits.load(std::memory_order_acquire));
    if (out.visits == 0) return out;
    const go::Color mover = root_game.to_move();
    const go::Color next = go::opposite(mover);
    out.margin_black = analysis.margin(0) / out.visits;
    out.has_win = values_wins();
    if (out.has_win) out.win_black = win_black(0, mover);
    out.ownership.resize(area);
    for (int i = 0; i < area; ++i) {
      out.ownership[i] = static_cast<float>(static_cast<double>(root_owner_sum[i]) /
                                            (127.0 * static_cast<double>(root_owner_weight)));
    }
    // Critical points: Cov(owner, value) over the evaluated positions, E[o v] - E[o] E[v]: high where
    // the point's fate and the result go together across the lines the search read.
    out.critical.resize(area);
    out.critical_in_points = !values_wins();
    const double w = static_cast<double>(root_owner_weight);
    const double mean_v = root_value_sum / w;
    for (int i = 0; i < area; ++i) {
      out.critical[i] = static_cast<float>(root_owner_value_sum[i] / (127.0 * w) - out.ownership[i] * mean_v);
    }

    struct Candidate {
      uint32_t edge, child, visits;
      double q;
    };
    std::vector<Candidate> candidates;
    for (uint32_t i = 0; i < root.num_edges; ++i) {
      const uint32_t c = edges[root.first_edge + i].child.load(std::memory_order_acquire);
      const uint32_t v = c != 0 ? nodes[c].visits.load(std::memory_order_acquire) : 0;
      if (v > 0) candidates.push_back({root.first_edge + i, c, v, -nodes[c].q.load(std::memory_order_relaxed)});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
      return a.visits != b.visits ? a.visits > b.visits : a.q > b.q;
    });
    if (static_cast<int>(candidates.size()) > max_moves) candidates.resize(std::max(max_moves, 0));
    for (const Candidate& candidate : candidates) {
      MoveAnalysis move;
      const Edge& edge = edges[candidate.edge];
      move.move = edge.move;
      move.visits = candidate.visits;
      move.prior = edge.prior;
      move.margin_black = analysis.margin(candidate.child) / candidate.visits;
      if (out.has_win) move.win_black = win_black(candidate.child, next);
      move.ownership = subtree_ownership(candidate.child);
      uint32_t id = candidate.child;
      while (move.pv.size() < kMaxPvMoves) {
        const Node& node = nodes[id];
        if (node.terminal) break;
        uint32_t best = 0, best_visits = 0;
        go::Point best_move = go::kPass;
        for (uint32_t i = 0; i < node.num_edges; ++i) {
          const Edge& e = edges[node.first_edge + i];
          const uint32_t c = e.child.load(std::memory_order_acquire);
          const uint32_t v = c != 0 ? nodes[c].visits.load(std::memory_order_acquire) : 0;
          if (v > best_visits) {
            best = c;
            best_visits = v;
            best_move = e.move;
          }
        }
        if (best == 0) break;
        move.pv.push_back(best_move);
        id = best;
      }
      out.moves.push_back(std::move(move));
    }
    return out;
  }

  // Checks the analysis of a subtree against its statistics.
  bool validate_analysis(uint32_t id, std::vector<int64_t>& sum, int64_t& weight) const {
    const Node& node = nodes[id];
    const uint32_t visits = node.visits.load();
    const int8_t* owner = analysis.owner(id);
    int total = 0;
    for (int i = 0; i < area; ++i) total += owner[i];
    if (node.terminal) {
      for (int i = 0; i < area; ++i) {
        if (owner[i] != 0 && owner[i] != 127 && owner[i] != -127) return false;
        sum[i] += int64_t{visits} * owner[i];
      }
      weight += visits;
      return std::fabs(analysis.margin(id) - visits * (total / 127.0)) <= 1e-6 * (1.0 + visits);
    }
    for (int i = 0; i < area; ++i) sum[i] += owner[i];
    ++weight;
    double children = 0;
    for (uint32_t i = 0; i < node.num_edges; ++i) {
      const uint32_t c = edges[node.first_edge + i].child.load();
      if (c == 0) continue;
      if (!validate_analysis(c, sum, weight)) return false;
      children += analysis.margin(c);
    }
    // What remains is this position's own margin, which its rounded ownership must match.
    const double own = analysis.margin(id) - children;
    return std::fabs(own - total / 127.0) <= 0.5 * area / 127.0 + 1e-6;
  }

  // ---- Work scheduling ----

  bool more_work_possible(int count) const {
    if (count >= budget) return false;
    if (count < required) return true;
    if (ponder_stop != nullptr && ponder_stop->load(std::memory_order_relaxed)) return false;
    if (interrupt != nullptr && interrupt->load(std::memory_order_relaxed)) return false;
    return !decided.load(std::memory_order_relaxed) && !tree_full.load(std::memory_order_relaxed) &&
           Clock::now() < (unsettled.load(std::memory_order_relaxed) ? extended_deadline : deadline);
  }

  // Inspects the root every few visits. The search is unsettled while a visited move
  // has a higher mean than the most-visited one, which allows the longer time limit.
  // It stops once the runner-up cannot catch the leader with all the visits that
  // remain under the current limit, counting everything in flight. A tie never stops it.
  void check_root(int done) {
    const Node& root = nodes[0];
    if (root.visits.load(std::memory_order_acquire) == 0) return;
    if (cfg.early_stop && root.num_edges == 1 && deadline != Clock::time_point::max() &&
        ponder_stop == nullptr) {
      decided.store(true, std::memory_order_relaxed);  // A forced move needs no clock time.
      return;
    }
    if (root.num_edges < 2) return;
    uint32_t first = 0, second = 0;
    double leader_q = -std::numeric_limits<double>::infinity();
    double best_q = -std::numeric_limits<double>::infinity();
    const Edge* run = &edges[root.first_edge];
    for (uint32_t i = 0; i < root.num_edges; ++i) {
      const uint32_t c = run[i].child.load(std::memory_order_acquire);
      const uint32_t v = c != 0 ? nodes[c].visits.load(std::memory_order_acquire) : 0;
      if (v == 0) continue;
      const double q = -nodes[c].q.load(std::memory_order_relaxed);
      best_q = std::max(best_q, q);
      if (v > first) {
        second = first;
        first = v;
        leader_q = q;
      } else {
        if (v == first) leader_q = std::max(leader_q, q);  // choose_move breaks ties by mean.
        if (v > second) second = v;
      }
    }
    const bool extendable = extended_deadline > deadline;
    const bool is_unsettled = extendable && best_q > leader_q;
    if (extendable) {
      unsettled.store(is_unsettled, std::memory_order_relaxed);
      if (is_unsettled && Clock::now() >= deadline) extended.store(true, std::memory_order_relaxed);
    }
    if (!cfg.early_stop) return;

    double remaining = budget - done;
    if (deadline != Clock::time_point::max()) {
      // With a clock, the visits still to come are estimated from the speed so far.
      if (done < kMinVisitsForRate) return;
      const auto now = Clock::now();
      const double elapsed = std::chrono::duration<double>(now - run_started).count();
      if (elapsed >= kMinSecondsForRate && !rate_marked.exchange(true, std::memory_order_relaxed)) {
        rate_mark_time = now;  // Read only after the workers have joined.
        rate_mark_done = done;
      }
      // Early on, the speed so far mostly measures the GPU waking up.
      if (elapsed < kMinSecondsForRate && sustained_rate <= 0) return;
      const double rate = std::max(done / std::max(elapsed, 1e-9), sustained_rate);
      const double left =
          std::chrono::duration<double>((is_unsettled ? extended_deadline : deadline) - now).count();
      const int outstanding = claimed.load(std::memory_order_acquire) - done;
      remaining = std::min(remaining, rate * std::max(left, 0.0) + std::max(outstanding, 0));
    }
    if (ponder_stop == nullptr && first > second && first - second > remaining) {
      decided.store(true, std::memory_order_relaxed);
    }
  }

  bool claim() {
    if (cfg.inflight_scale > 0) {
      const double root_visits = nodes[0].visits.load(std::memory_order_relaxed);
      const int cap = std::max(1, static_cast<int>(std::min<double>(
                                      cfg.inflight, cfg.inflight_scale * std::sqrt(root_visits + 1))));
      if (claimed.load(std::memory_order_acquire) - finished.load(std::memory_order_acquire) >= cap) {
        return false;
      }
    }
    const int count = claimed.fetch_add(1, std::memory_order_acq_rel);
    if (more_work_possible(count)) return true;
    claimed.fetch_sub(1, std::memory_order_acq_rel);
    return false;
  }

  void work_finished() {
    const int done = finished.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (done % kStopCheckEvery == 0) {
      if (tree_is_full()) tree_full.store(true, std::memory_order_relaxed);
      if (cfg.early_stop || extended_deadline > deadline) check_root(done);
    }
    if (waiting.load(std::memory_order_relaxed) > 0) worker_cv.notify_all();
  }

  Request* take_free_request() {
    std::lock_guard<std::mutex> lock(queue_mutex);
    if (free_requests.empty()) return nullptr;
    Request* r = free_requests.back();
    free_requests.pop_back();
    return r;
  }

  void return_request(Request* r) {
    std::lock_guard<std::mutex> lock(queue_mutex);
    free_requests.push_back(r);
  }

  Request* take_completed() {
    if (completed_count.load(std::memory_order_acquire) == 0) return nullptr;
    std::lock_guard<std::mutex> lock(queue_mutex);
    if (completed.empty()) return nullptr;
    Request* r = completed.front();
    completed.pop_front();
    completed_count.fetch_sub(1, std::memory_order_release);
    return r;
  }

  void stop_producing() {
    if (producing.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      // Taking the lock ensures a lane about to sleep cannot miss this wakeup.
      { std::lock_guard<std::mutex> lock(queue_mutex); }
      lane_cv.notify_all();
    }
  }

  // Starts one descent. Returns false if no new work could be started right now.
  bool start_descent(Worker& w) {
    if (!claim()) return false;
    Request* r = take_free_request();
    if (r == nullptr) {
      claimed.fetch_sub(1, std::memory_order_acq_rel);
      return false;
    }
    producing.fetch_add(1, std::memory_order_acq_rel);
    const Descent result = descend(w);

    if (result == Descent::kBlocked) {
      blocked_descents.fetch_add(1, std::memory_order_relaxed);
      return_request(r);
      claimed.fetch_sub(1, std::memory_order_acq_rel);
      stop_producing();
      return false;
    }
    if (result == Descent::kCollision) {
      collisions.fetch_add(1, std::memory_order_relaxed);
      w.collisions.push_back(w.path);
      return_request(r);
      claimed.fetch_sub(1, std::memory_order_acq_rel);
      stop_producing();
      return true;
    }
    if (result == Descent::kTerminal) {
      backup_terminal(w.path);
      terminal_visits.fetch_add(1, std::memory_order_relaxed);
      return_request(r);
      stop_producing();
      work_finished();
      return true;
    }

    w.game = root_game;
    for (go::Point move : w.moves) {
      if (!w.game.play(move)) throw std::logic_error("ParallelSearch: illegal move in tree");
    }
    if (w.game.is_over()) {
      finish_leaf(w.path, w.game);
      terminal_visits.fetch_add(1, std::memory_order_relaxed);
      return_request(r);
      stop_producing();
      work_finished();
      return true;
    }

    w.game.classify_moves(r->legal, w.superko);
    r->symmetry =
        cfg.random_symmetry ? symmetries.get(static_cast<int>(w.rng() % nn::kNumSymmetries)) : nullptr;
    nn::encode_raw(w.game, w.superko, r->symmetry, r->raw.data(), r->global, ladder_inputs);
    r->komi_for_mover = static_cast<float>(komi_for(w.game.to_move()));
    r->pass_value =
        w.game.previous_was_pass() ? terminal_value(w.game, +1) : -std::numeric_limits<float>::infinity();
    r->mover = w.game.to_move();
    r->path.swap(w.path);
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      queued.push_back(r);
    }
    lane_cv.notify_one();
    stop_producing();
    return true;
  }

  // Returns true when this worker should exit.
  bool wait_for_work() {
    std::unique_lock<std::mutex> lock(queue_mutex);
    if (failed.load(std::memory_order_acquire)) return true;
    if (!completed.empty()) return false;
    const int count = claimed.load(std::memory_order_acquire);
    if (finished.load(std::memory_order_acquire) == count && !more_work_possible(count)) {
      worker_cv.notify_all();
      return true;
    }
    waiting.fetch_add(1, std::memory_order_relaxed);
    worker_cv.wait_for(lock, std::chrono::microseconds(200));
    waiting.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }

  void record_failure(std::exception_ptr e) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      if (!error) error = e;
      failed.store(true, std::memory_order_release);
    }
    worker_cv.notify_all();
    lane_cv.notify_all();
  }

  void worker_loop(int index) {
    try {
      Worker w(n, cfg.seed * 1000003ULL + run_counter * 4099ULL + static_cast<uint64_t>(index));
      while (!failed.load(std::memory_order_acquire)) {
        release_collisions(w);
        if (Request* r = take_completed()) {
          expand_and_backup(w, *r);
          evaluations.fetch_add(1, std::memory_order_relaxed);
          return_request(r);
          work_finished();
          continue;
        }
        if (start_descent(w)) continue;
        if (wait_for_work()) break;
      }
      release_collisions(w);
    } catch (...) {
      record_failure(std::current_exception());
    }
  }

  void lane_loop(int index) {
    try {
      InferenceLane& lane = *lanes[index];
      const size_t raw_bytes = static_cast<size_t>(nn::kRawPlanes) * area * sizeof(int16_t);
      const size_t policy_bytes = static_cast<size_t>(area + 1) * sizeof(float);
      const auto wait = std::chrono::duration_cast<Clock::duration>(
          std::chrono::duration<double, std::milli>(cfg.batch_wait_ms));
      std::vector<Request*> batch;
      while (true) {
        batch.clear();
        {
          std::unique_lock<std::mutex> lock(queue_mutex);
          lane_cv.wait(lock, [&] {
            return !queued.empty() || closing || failed.load(std::memory_order_acquire);
          });
          if (failed.load(std::memory_order_acquire) || queued.empty()) return;
          // Coalesce only while some worker may still add to this batch.
          lane_cv.wait_until(lock, Clock::now() + wait, [&] {
            return queued.size() >= static_cast<size_t>(cfg.batch) || closing ||
                   producing.load(std::memory_order_acquire) == 0 ||
                   failed.load(std::memory_order_acquire);
          });
          if (failed.load(std::memory_order_acquire)) return;
          while (!queued.empty() && batch.size() < static_cast<size_t>(cfg.batch)) {
            batch.push_back(queued.front());
            queued.pop_front();
          }
        }
        if (batch.empty()) continue;  // Another lane took the work.

        for (size_t i = 0; i < batch.size(); ++i) {
          std::memcpy(lane.spatial(static_cast<int>(i)), batch[i]->raw.data(), raw_bytes);
          std::memcpy(lane.global(static_cast<int>(i)), batch[i]->global, sizeof batch[i]->global);
          if (values_wins()) lane.set_komi(static_cast<int>(i), batch[i]->komi_for_mover);
        }
        lane.forward(static_cast<int>(batch.size()));
        for (size_t i = 0; i < batch.size(); ++i) {
          std::memcpy(batch[i]->policy.data(), lane.policy(static_cast<int>(i)), policy_bytes);
          batch[i]->score = lane.score(static_cast<int>(i));
          batch[i]->win = values_wins() ? lane.win(static_cast<int>(i)) : 0.0f;
          if (cfg.track_analysis) {
            const float* owner = lane.ownership(static_cast<int>(i));
            if (owner == nullptr) throw std::runtime_error("the network gave no ownership");
            std::memcpy(batch[i]->ownership.data(), owner, static_cast<size_t>(area) * sizeof(float));
          }
        }
        batches.fetch_add(1, std::memory_order_relaxed);
        {
          std::lock_guard<std::mutex> lock(queue_mutex);
          completed.insert(completed.end(), batch.begin(), batch.end());
          completed_count.fetch_add(static_cast<int>(batch.size()), std::memory_order_release);
        }
        worker_cv.notify_all();
      }
    } catch (...) {
      record_failure(std::current_exception());
    }
  }

  void run(const SearchLimits& limits) {
    const auto started = Clock::now();
    stats = SearchStats{};
    const int have = static_cast<int>(nodes[0].visits.load(std::memory_order_relaxed));
    required = std::max(0, 2 - have);
    budget = std::max(required, limits.visits - have);
    if (budget <= 0) return;

    deadline = limits.seconds >= 1e9
                   ? Clock::time_point::max()
                   : started + std::chrono::duration_cast<Clock::duration>(
                                   std::chrono::duration<double>(std::max(0.0, limits.seconds)));
    extended_deadline = deadline;
    if (deadline != Clock::time_point::max() && limits.extended_seconds > limits.seconds) {
      extended_deadline = started + std::chrono::duration_cast<Clock::duration>(
                                        std::chrono::duration<double>(limits.extended_seconds));
    }
    unsettled.store(false);
    extended.store(false);
    claimed.store(0);
    finished.store(0);
    producing.store(0);
    waiting.store(0);
    completed_count.store(0);
    evaluations.store(0);
    batches.store(0);
    terminal_visits.store(0);
    blocked_descents.store(0);
    collisions.store(0);
    collisions_held.store(0);
    failed.store(false);
    decided.store(false);
    ponder_stop = limits.ponder_stop;
    interrupt = limits.interrupt;
    tree_limit = ponder_stop != nullptr ? cfg.max_tree_bytes / 2 : cfg.max_tree_bytes;
    tree_full.store(tree_is_full());
    rate_marked.store(false);
    run_started = started;
    root_claimed.store(false);
    closing = false;
    error = nullptr;
    queued.clear();
    completed.clear();
    free_requests.clear();
    for (Request& r : requests) free_requests.push_back(&r);
    ++run_counter;

    std::vector<std::thread> lane_threads, worker_threads;
    try {
      for (int i = 0; i < cfg.lanes; ++i) lane_threads.emplace_back([this, i] { lane_loop(i); });
      for (int i = 0; i < cfg.threads; ++i) worker_threads.emplace_back([this, i] { worker_loop(i); });
    } catch (...) {
      record_failure(std::current_exception());  // Threads already started see this and exit.
    }
    for (auto& t : worker_threads) t.join();
    {
      std::lock_guard<std::mutex> lock(queue_mutex);
      closing = true;
    }
    lane_cv.notify_all();
    for (auto& t : lane_threads) t.join();

    if (error) {
      std::lock_guard<std::mutex> lock(backup_mutex);  // analyze() may be reading.
      reset_tree();  // Reservations from the failed search cannot be recovered.
      std::rethrow_exception(error);
    }
    stats.evaluations = evaluations.load();
    stats.batches = batches.load();
    stats.terminal_visits = terminal_visits.load();
    stats.blocked_descents = blocked_descents.load();
    stats.collisions = collisions.load();
    stats.early_stopped = decided.load();
    stats.tree_full = tree_full.load();
    stats.extended = extended.load();
    const auto ended = Clock::now();
    stats.seconds = std::chrono::duration<double>(ended - started).count();
    // The speed to remember excludes the time the GPU spent waking up. A search too
    // short to measure it leaves the previous value alone.
    if (rate_marked.load()) {
      const double span = std::chrono::duration<double>(ended - rate_mark_time).count();
      const int visits = finished.load() - rate_mark_done;
      if (span >= kMinSecondsForRate && visits >= kMinVisitsForRate) sustained_rate = visits / span;
    }
  }

  // ---- Validation ----

  bool validate_node(uint32_t id, const go::Game& game, double& sum_squares) const {
    const Node& node = nodes[id];
    const uint32_t node_visits = node.visits.load();
    if (node_visits == 0 || node.pending.load() != 0) return false;
    double total = 0;
    if (node.terminal) {
      if (!game.is_over() || node.net_value != terminal_value(game, -1)) return false;
      total = static_cast<double>(node_visits) * node.net_value;
      sum_squares = static_cast<double>(node_visits) * node.net_value * node.net_value;
    } else {
      if (game.is_over() || node.num_edges == 0) return false;
      std::vector<go::Point> legal;
      go::PointMask superko;
      game.classify_moves(legal, superko);
      if (node.num_edges != legal.size() + 1) return false;

      std::vector<uint8_t> seen(go::kNumPoints, 0);
      total = node.net_value;
      sum_squares = static_cast<double>(node.net_value) * node.net_value;
      uint32_t child_visits = 0;
      double prior_sum = 0;
      for (uint32_t i = 0; i < node.num_edges; ++i) {
        const Edge& e = edges[node.first_edge + i];
        if (seen[e.move] || !game.is_legal(e.move) || !(e.prior >= 0)) return false;
        seen[e.move] = 1;
        prior_sum += e.prior;
        const uint32_t c = e.child.load();
        if (c == 0) continue;
        go::Game next = game;
        next.play(e.move);
        double child_squares = 0;
        if (!validate_node(c, next, child_squares)) return false;
        const Node& child = nodes[c];
        total -= child.q.load() * child.visits.load();
        sum_squares += child_squares;
        child_visits += child.visits.load();
      }
      if (node_visits != child_visits + 1) return false;
      if (!(std::fabs(prior_sum - 1.0) <= 1e-3)) return false;
    }
    const double visits = node_visits;
    const double q = node.q.load();
    if (std::fabs(q * visits - total) > 1e-6 * (1 + std::fabs(total))) return false;
    const double expected_m2 = sum_squares - visits * q * q;
    const double m2 = node.m2.load();
    return m2 >= -1e-6 && std::fabs(m2 - expected_m2) <= 1e-6 * (1 + sum_squares);
  }

  Params params;
  ParallelConfig cfg;
  Utility utility;
  double root_pass_bonus = 0, root_pass_prior = 0;  // set_root_pass_bonus.
  int n, area;
  double root_sigma_prior;
  nn::Symmetries symmetries;
  go::Game root_game;
  std::vector<std::unique_ptr<InferenceLane>> lanes;
  std::vector<Request> requests;

  Pool<Node> nodes, spare_nodes;
  Pool<Edge> edges, spare_edges;
  AnalysisPool analysis, spare_analysis;
  bool ladder_inputs;  // The network reads the ladder plane.
  std::vector<int64_t> root_owner_sum;  // Rounded ownership over the root's subtree.
  int64_t root_owner_weight = 0;
  std::vector<double> root_owner_value_sum;  // Of ownership times the leaf's value, as root_owner_sum.
  double root_value_sum = 0;                  // Of the leaves' values, weighted as root_owner_weight.
  mutable std::mutex backup_mutex;

  std::mutex queue_mutex;
  std::condition_variable lane_cv, worker_cv;
  std::deque<Request*> queued, completed;
  std::vector<Request*> free_requests;
  bool closing = false;
  std::exception_ptr error;

  int budget = 0, required = 0;
  Clock::time_point deadline{}, extended_deadline{};
  uint64_t run_counter = 0;
  std::atomic<int> claimed{0}, finished{0}, producing{0}, waiting{0}, completed_count{0};
  std::atomic<long> evaluations{0}, batches{0}, terminal_visits{0}, blocked_descents{0}, collisions{0};
  std::atomic<int> collisions_held{0};
  std::atomic<bool> failed{false}, root_claimed{false}, decided{false}, tree_full{false};
  std::atomic<bool> unsettled{false}, extended{false};
  Clock::time_point run_started{};
  double sustained_rate = 0;  // Visits per second after waking, from the last search that measured it.
  std::atomic<bool> rate_marked{false};
  Clock::time_point rate_mark_time{};
  int rate_mark_done = 0;
  const std::atomic<bool>* ponder_stop = nullptr;  // Set for the length of a background search.
  const std::atomic<bool>* interrupt = nullptr;    // Set when a person can ask for the move now.
  uint64_t tree_limit = 0;
  SearchStats stats;
};

ParallelSearch::ParallelSearch(const Params& params, const ParallelConfig& config, int board_size,
                               InferenceBackend& backend)
    : impl_(std::make_unique<Impl>(params, config, board_size, backend)) {}

ParallelSearch::~ParallelSearch() = default;

void ParallelSearch::set_root(const go::Game& game) {
  check_komi(game, impl_->utility);
  impl_->root_game = game;
  impl_->reset_tree();
}

void ParallelSearch::advance(go::Point move) {
  Impl& s = *impl_;
  const Node& root = s.nodes[0];
  uint32_t child = 0;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = s.edges[root.first_edge + i];
    if (e.move == move) {
      child = e.child.load(std::memory_order_relaxed);
      break;
    }
  }
  if (!s.root_game.play(move)) throw std::logic_error("ParallelSearch::advance: illegal move");
  if (child == 0) {
    s.reset_tree();
  } else {
    s.compact(child);
  }
}

void ParallelSearch::set_root_pass_bonus(double bonus, double prior_floor) {
  impl_->root_pass_bonus = bonus;
  impl_->root_pass_prior = prior_floor;
}

void ParallelSearch::set_utility(const Utility& utility) {
  utility.check();
  check_komi(impl_->root_game, utility);
  impl_->utility = utility;
  impl_->reset_tree();
}

void ParallelSearch::run(const SearchLimits& limits) { impl_->run(limits); }

const go::Game& ParallelSearch::root_game() const { return impl_->root_game; }

int ParallelSearch::root_visits() const {
  return static_cast<int>(impl_->nodes[0].visits.load(std::memory_order_relaxed));
}

double ParallelSearch::root_value() const {
  return impl_->nodes[0].q.load(std::memory_order_relaxed);
}

void ParallelSearch::root_visit_counts(uint32_t* out) const {
  const Impl& s = *impl_;
  std::fill_n(out, s.area + 1, 0u);
  const Node& root = s.nodes[0];
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = s.edges[root.first_edge + i];
    const uint32_t c = e.child.load(std::memory_order_relaxed);
    if (c != 0) out[go::point_index(e.move, s.n)] = s.nodes[c].visits.load(std::memory_order_relaxed);
  }
}

double ParallelSearch::move_value(go::Point move) const {
  const Impl& s = *impl_;
  const Node& root = s.nodes[0];
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = s.edges[root.first_edge + i];
    if (e.move != move) continue;
    const uint32_t c = e.child.load(std::memory_order_relaxed);
    if (c == 0 || s.nodes[c].visits.load(std::memory_order_relaxed) == 0) break;
    return -s.nodes[c].q.load(std::memory_order_relaxed);
  }
  return std::numeric_limits<double>::quiet_NaN();
}

go::Point ParallelSearch::choose_move() const {
  const Impl& s = *impl_;
  const Node& root = s.nodes[0];
  if (root.num_edges == 0) throw std::logic_error("ParallelSearch::choose_move: root not expanded");
  go::Point best = go::kPass;
  uint32_t best_visits = 0;
  double best_q = -std::numeric_limits<double>::infinity();
  float best_prior = -1;
  for (uint32_t i = 0; i < root.num_edges; ++i) {
    const Edge& e = s.edges[root.first_edge + i];
    const uint32_t c = e.child.load(std::memory_order_relaxed);
    const uint32_t v = c != 0 ? s.nodes[c].visits.load(std::memory_order_relaxed) : 0;
    const double q = v > 0 ? -s.nodes[c].q.load(std::memory_order_relaxed) : 0.0;
    const bool better = v > best_visits || (v == best_visits && v > 0 && q > best_q) ||
                        (v == 0 && best_visits == 0 && e.prior > best_prior);
    if (better) {
      best = e.move;
      best_visits = v;
      best_q = q;
      best_prior = e.prior;
    }
  }
  return best;
}

const SearchStats& ParallelSearch::last_stats() const { return impl_->stats; }

SearchAnalysis ParallelSearch::analyze(int max_moves) const { return impl_->analyze(max_moves); }

uint64_t ParallelSearch::tree_bytes() const { return impl_->tree_bytes(); }

uint64_t ParallelSearch::reserved_bytes() const {
  const Impl& s = *impl_;
  return s.nodes.reserved_bytes() + s.edges.reserved_bytes() + s.spare_nodes.reserved_bytes() +
         s.spare_edges.reserved_bytes() + s.analysis.reserved_bytes() + s.spare_analysis.reserved_bytes();
}

bool ParallelSearch::validate() const {
  double sum_squares = 0;
  if (!impl_->validate_node(0, impl_->root_game, sum_squares)) return false;
  if (!impl_->cfg.track_analysis) return true;
  std::vector<int64_t> sum(impl_->area, 0);
  int64_t weight = 0;
  return impl_->validate_analysis(0, sum, weight) && sum == impl_->root_owner_sum &&
         weight == impl_->root_owner_weight;
}

}  // namespace search
