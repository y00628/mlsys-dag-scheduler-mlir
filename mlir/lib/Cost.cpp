#include "Sched/Sched.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <set>

#include "../../source/evaluator.h"

namespace mlsys::sched {

namespace {
std::vector<int64_t> dimCandidates(int64_t dim, int64_t native, int64_t step) {
  std::set<int64_t> v;
  auto add = [&](int64_t x) { v.insert(std::max<int64_t>(1, std::min(dim, x))); };
  add(dim);
  for (int64_t x = native; x < dim; x *= 2) add(x);  // native * 2^i
  add(native);
  add(native / 2);
  add(native / 4);
  for (int64_t x = dim / 2; x >= 1 && x >= native / 4; x /= 2) add(x);
  if (step > 0)
    for (int64_t x = step; x < dim; x += step) add(x);
  return {v.rbegin(), v.rend()};
}

// Alternative tile visiting orders for a tw x th tile grid (index = row * tw + col).
std::vector<std::vector<int64_t>> traversalVariants(int64_t tw, int64_t th) {
  std::vector<std::vector<int64_t>> out;
  if (tw <= 1 || th <= 1) return out;
  std::vector<int64_t> colMajor, rowSnake, colSnake;
  for (int64_t c = 0; c < tw; ++c)
    for (int64_t r = 0; r < th; ++r) colMajor.push_back(r * tw + c);
  for (int64_t r = 0; r < th; ++r)
    for (int64_t i = 0; i < tw; ++i) rowSnake.push_back(r * tw + ((r & 1) ? tw - 1 - i : i));
  for (int64_t c = 0; c < tw; ++c)
    for (int64_t i = 0; i < th; ++i) colSnake.push_back(((c & 1) ? th - 1 - i : i) * tw + c);
  return {colMajor, rowSnake, colSnake};
}
}  // namespace

static std::optional<GroupCost> bestGroupCostUncached(const Problem& p,
                                                      const std::vector<size_t>& op_ids,
                                                      const SearchOptions& opts);

std::optional<GroupCost> bestGroupCost(const Problem& p,
                                       const std::vector<size_t>& op_ids,
                                       const SearchOptions& opts) {
  // Single-op groups depend only on shapes and hardware, and repeat across layers: memoize.
  static std::map<std::string, std::optional<GroupCost>> memo;
  static std::mutex memoMutex;
  std::string memoKey;
  if (op_ids.size() == 1) {
    const auto& op = p.ops[op_ids[0]];
    memoKey = op.op_type + "|" + std::to_string(op.base_cost);
    for (size_t t : op.inputs) memoKey += "|" + std::to_string(p.tensors[t].width) + "x" + std::to_string(p.tensors[t].height);
    memoKey += "->" + std::to_string(p.tensors[op.outputs[0]].width) + "x" + std::to_string(p.tensors[op.outputs[0]].height);
    memoKey += "|hw" + std::to_string(p.fast_memory_capacity) + "," + std::to_string(p.slow_memory_bandwidth) + "," +
               std::to_string(p.native_granularity.width) + "," + std::to_string(p.native_granularity.height) +
               "|opt" + std::to_string(opts.traversal) + "," + std::to_string(opts.gridStep) + "," +
               std::to_string(opts.refineStep) + "," + std::to_string(opts.maxGridSteps);
    std::lock_guard<std::mutex> lock(memoMutex);
    auto it = memo.find(memoKey);
    if (it != memo.end()) return it->second;
  }
  auto result = bestGroupCostUncached(p, op_ids, opts);
  if (!memoKey.empty()) {
    std::lock_guard<std::mutex> lock(memoMutex);
    memo[memoKey] = result;
  }
  return result;
}

static std::optional<GroupCost> bestGroupCostUncached(const Problem& p,
                                                      const std::vector<size_t>& op_ids,
                                                      const SearchOptions& opts) {
  int64_t maxW = 1, maxH = 1, maxK = 0;
  std::set<std::pair<int64_t, int64_t>> shapes;
  for (size_t id : op_ids) {
    const auto& op = p.ops[id];
    for (size_t t : op.outputs) {
      maxW = std::max(maxW, p.tensors[t].width);
      maxH = std::max(maxH, p.tensors[t].height);
      shapes.insert({p.tensors[t].width, p.tensors[t].height});
    }
    if (op.op_type == "MatMul") maxK = std::max(maxK, p.tensors[op.inputs[0]].width);
  }
  // Keep the dense grid affordable: coarsen its step until it has at most ~20000 combinations.
  int64_t effStep = opts.gridStep;
  auto cnt = [](int64_t d, int64_t st) { return std::max<int64_t>(1, d / st); };
  while (effStep > 0 && cnt(maxW, effStep) * cnt(maxH, effStep) * (maxK ? cnt(maxK, effStep) : 1) > 20000)
    effStep *= 2;
  std::vector<int64_t> ks;
  if (maxK == 0) ks = {1};
  else ks = dimCandidates(maxK, std::max<int64_t>(1, p.native_granularity.depth), effStep);

  const SubgraphEvaluator evaluator(p);
  Subgraph sg;
  sg.op_ids = op_ids;
  std::optional<GroupCost> best;
  auto consider = [&](const Granularity& g, const std::optional<std::vector<int64_t>>& order, double lat) {
    if (!best || lat < best->latency - 1e-9) best = GroupCost{g, lat, order};
    return true;
  };
  // Evaluates granularity g (plus traversal variants); returns true if it improved `best`.
  auto tryGranularity = [&](const Granularity& g) {
    sg.granularity = g;
    sg.traversal_order.reset();
    double before = best ? best->latency : std::numeric_limits<double>::infinity();
    SubgraphEvaluation ev;
    if (!evaluator.Evaluate(sg, {}, &ev) || !ev.valid) return false;
    consider(g, std::nullopt, ev.latency);
    if (opts.traversal) {
      // The evaluator derives the tile grid from one reference output; try every distinct
      // output shape in the group and let it reject orders of the wrong size.
      for (auto [sw, sh] : shapes) {
        int64_t tw = (sw + g.width - 1) / g.width, th = (sh + g.height - 1) / g.height;
        for (auto& order : traversalVariants(tw, th)) {
          sg.traversal_order = order;
          SubgraphEvaluation e2;
          if (evaluator.Evaluate(sg, {}, &e2) && e2.valid) consider(g, order, e2.latency);
        }
        sg.traversal_order.reset();
      }
    }
    return best->latency < before - 1e-9;
  };

  auto ceilDiv = [](int64_t a, int64_t b) { return (a + b - 1) / b; };
  // Candidates needing huge numbers of tile steps are slow to simulate and never win in practice
  // (chosen schedules use <1k steps), so skip them; fall back to everything if nothing is valid.
  auto sweep = [&](int64_t cap) {
    for (int64_t w : dimCandidates(maxW, p.native_granularity.width, effStep))
      for (int64_t h : dimCandidates(maxH, p.native_granularity.height, effStep))
        for (int64_t k : ks) {
          int64_t steps = ceilDiv(maxW, w) * ceilDiv(maxH, h) * (maxK ? ceilDiv(maxK, k) : 1);
          if (steps > cap) continue;
          tryGranularity({w, h, k});
        }
  };
  sweep(opts.maxGridSteps);
  if (!best) sweep(std::numeric_limits<int64_t>::max());

  // Hill-climb around the best candidate with shrinking step sizes.
  if (best && opts.refineStep > 0) {
    for (int64_t d = opts.refineStep; d >= 4; d /= 2) {
      bool improved = true;
      while (improved) {
        improved = false;
        Granularity g = best->granularity;
        for (int dw = -1; dw <= 1; ++dw)
          for (int dh = -1; dh <= 1; ++dh)
            for (int dk = -1; dk <= (maxK ? 1 : -1); ++dk) {
              if (!dw && !dh && !dk) continue;
              Granularity c{std::clamp<int64_t>(g.width + dw * d, 1, maxW),
                            std::clamp<int64_t>(g.height + dh * d, 1, maxH),
                            maxK ? std::clamp<int64_t>(g.depth + dk * d, 1, maxK) : 1};
              if (c.width == g.width && c.height == g.height && c.depth == g.depth) continue;
              if (tryGranularity(c)) improved = true;
            }
      }
    }
  }
  return best;
}

}  // namespace mlsys::sched
