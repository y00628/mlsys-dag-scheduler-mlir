#include "Sched/Sched.h"
#include "Sched/SchedOps.h"

#include <algorithm>
#include <map>
#include <queue>
#include <set>

#include <chrono>
#include <random>

#include "mlir/Pass/PassRegistry.h"
#include "../../source/evaluator.h"

using namespace mlir;

namespace mlsys::sched {
namespace {

func::FuncOp getFunc(ModuleOp m) {
  func::FuncOp f;
  m.walk([&](func::FuncOp fn) { if (!f) f = fn; });
  return f;
}

// op_id -> Operation*, plus current grouping as lists of op ids (IR order).
struct IRView {
  std::map<int64_t, Operation*> byId;
  std::vector<std::vector<size_t>> groups;
};

int64_t opIdOf(Operation* op) {
  if (auto m = dyn_cast<MatMulOp>(op)) return m.getOpId();
  if (auto q = dyn_cast<PointwiseOp>(op)) return q.getOpId();
  return -1;
}

IRView readView(func::FuncOp func) {
  IRView v;
  for (Operation& top : func.getBody().front()) {
    if (auto g = dyn_cast<GroupOp>(&top)) {
      v.groups.emplace_back();
      g.walk([&](Operation* op) {
        if (opIdOf(op) >= 0) { v.byId[opIdOf(op)] = op; v.groups.back().push_back(opIdOf(op)); }
      });
    } else if (opIdOf(&top) >= 0) {
      v.byId[opIdOf(&top)] = &top;
      v.groups.push_back({(size_t)opIdOf(&top)});
    }
  }
  return v;
}

struct FormGroupsPass : PassWrapper<FormGroupsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormGroupsPass)
  StringRef getArgument() const final { return "sched-form-groups"; }
  StringRef getDescription() const final { return "Wrap every sched op in its own sched.group (no fusion)"; }
  void getDependentDialects(DialectRegistry& r) const override { r.insert<SchedDialect>(); }
  void runOnOperation() override {
    func::FuncOp func = getFunc(getOperation());
    IRView v = readView(func);
    std::vector<std::vector<Operation*>> part;
    for (auto& [id, op] : v.byId) part.push_back({op});
    regroup(func, part);
  }
};

struct SelectGranularityPass
    : PassWrapper<SelectGranularityPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectGranularityPass)
  SelectGranularityPass() = default;
  SelectGranularityPass(const SelectGranularityPass& o) : PassWrapper(o) {}
  Option<int64_t> gridStep{*this, "grid-step", llvm::cl::desc("add multiples of this as tile-size candidates (0 = sparse set)"), llvm::cl::init(0)};
  Option<int64_t> refineStep{*this, "refine-step", llvm::cl::desc("hill-climb tile sizes starting at this step (0 = off)"), llvm::cl::init(0)};
  Option<bool> traversal{*this, "traversal", llvm::cl::desc("also search tile traversal orders (slow; no gain on the released benchmarks)"), llvm::cl::init(false)};
  StringRef getArgument() const final { return "sched-select-granularity"; }
  StringRef getDescription() const final { return "Pick the best tile granularity [w,h,k] and tile traversal order for each sched.group"; }
  void getDependentDialects(DialectRegistry& r) const override { r.insert<SchedDialect>(); }
  void runOnOperation() override {
    ModuleOp module = getOperation();
    Problem p = extractProblem(module);
    func::FuncOp func = getFunc(module);
    for (Operation& top : func.getBody().front()) {
      auto g = dyn_cast<GroupOp>(&top);
      if (!g) continue;
      std::vector<size_t> ids;
      g.walk([&](Operation* op) { if (opIdOf(op) >= 0) ids.push_back(opIdOf(op)); });
      auto cost = bestGroupCost(p, ids, SearchOptions{.traversal = traversal, .gridStep = gridStep, .refineStep = refineStep});
      if (!cost) { g.emitError("no legal tile granularity fits in fast memory"); return signalPassFailure(); }
      g.setGranularityAttr(Builder(g).getDenseI64ArrayAttr(
          {cost->granularity.width, cost->granularity.height, cost->granularity.depth}));
      if (cost->traversal) g.setTraversalAttr(Builder(g).getDenseI64ArrayAttr(*cost->traversal));
      else g->removeAttr("traversal");
    }
  }
};

struct FuseGroupsPass : PassWrapper<FuseGroupsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseGroupsPass)
  FuseGroupsPass() = default;
  FuseGroupsPass(const FuseGroupsPass& o) : PassWrapper(o) {}
  Option<int64_t> gridStep{*this, "grid-step", llvm::cl::desc("add multiples of this as tile-size candidates (0 = sparse set)"), llvm::cl::init(0)};
  Option<int64_t> refineStep{*this, "refine-step", llvm::cl::desc("hill-climb tile sizes starting at this step (0 = off)"), llvm::cl::init(0)};
  Option<int> timeBudget{*this, "time-budget", llvm::cl::desc("seconds after which fusion search stops and keeps its best grouping"), llvm::cl::init(60)};
  Option<int> restarts{*this, "restarts", llvm::cl::desc("extra randomized descent runs sharing the cost cache"), llvm::cl::init(1)};
  StringRef getArgument() const final { return "sched-fuse-groups"; }
  StringRef getDescription() const final {
    return "Greedily merge connected, convex sched.groups while the evaluator-measured latency drops";
  }
  void getDependentDialects(DialectRegistry& r) const override { r.insert<SchedDialect>(); }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    func::FuncOp func = getFunc(module);
    Problem p = extractProblem(module);
    IRView view = readView(func);
    const size_t n = p.ops.size();

    // Op-level DAG.
    std::vector<int64_t> producer(p.tensors.size(), -1);
    for (size_t i = 0; i < n; ++i) producer[p.ops[i].outputs[0]] = i;
    std::vector<std::vector<size_t>> succ(n);
    std::vector<std::vector<size_t>> consumersOf(p.tensors.size());
    for (size_t i = 0; i < n; ++i)
      for (size_t t : p.ops[i].inputs) {
        consumersOf[t].push_back(i);
        if (producer[t] >= 0) succ[producer[t]].push_back(i);
      }

    std::map<std::vector<size_t>, std::optional<GroupCost>> cache;
    auto cost = [&](const std::vector<size_t>& g) -> std::optional<GroupCost>& {
      auto it = cache.find(g);
      if (it == cache.end()) it = cache.emplace(g, bestGroupCost(p, g, SearchOptions{.traversal = false, .gridStep = gridStep, .refineStep = refineStep})).first;
      return it->second;
    };
    // Convex: no path leaves the set and re-enters it.
    auto convex = [&](const std::vector<size_t>& s) {
      std::vector<char> in(n, 0), seen(n, 0);
      for (size_t o : s) in[o] = 1;
      std::vector<size_t> stack;
      for (size_t o : s) for (size_t v : succ[o]) if (!in[v] && !seen[v]) { seen[v] = 1; stack.push_back(v); }
      while (!stack.empty()) {
        size_t u = stack.back(); stack.pop_back();
        for (size_t v : succ[u]) {
          if (in[v]) return false;
          if (!seen[v]) { seen[v] = 1; stack.push_back(v); }
        }
      }
      return true;
    };

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeBudget);
    auto expired = [&] { return std::chrono::steady_clock::now() > deadline; };
    const SubgraphEvaluator evaluator(p);
    auto legal = [&](const std::vector<size_t>& m) { return evaluator.IsLegalGroup(m) && convex(m); };

    // One steepest-descent run; with rng, picks randomly among the best few merges.
    auto descend = [&](std::vector<std::vector<size_t>> groups, std::mt19937* rng) {
      for (auto& g : groups) std::sort(g.begin(), g.end());
      for (;;) {
        std::vector<int> owner(n, -1);
        for (size_t gi = 0; gi < groups.size(); ++gi) for (size_t o : groups[gi]) owner[o] = gi;
        std::set<std::pair<int, int>> pairs;  // groups joined by a data edge
        for (size_t i = 0; i < n; ++i)
          for (size_t v : succ[i]) if (owner[i] != owner[v]) pairs.insert({std::min(owner[i], owner[v]), std::max(owner[i], owner[v])});
        struct Move { double gain; int a, b; };
        std::vector<Move> moves;
        for (auto [a, b] : pairs) {
          if (expired()) break;
          auto& ca = cost(groups[a]); auto& cb = cost(groups[b]);
          if (!ca || !cb) continue;
          std::vector<size_t> m = groups[a];
          m.insert(m.end(), groups[b].begin(), groups[b].end());
          std::sort(m.begin(), m.end());
          if (!legal(m)) continue;
          auto& cm = cost(m);
          if (!cm) continue;
          double gain = ca->latency + cb->latency - cm->latency;
          if (gain > 1e-6) moves.push_back({gain, a, b});
        }
        if (moves.empty()) break;
        std::stable_sort(moves.begin(), moves.end(), [](const Move& x, const Move& y) { return x.gain > y.gain + 1e-6; });
        size_t pick = rng ? (*rng)() % std::min<size_t>(moves.size(), 3) : 0;
        auto& ga = groups[moves[pick].a];
        ga.insert(ga.end(), groups[moves[pick].b].begin(), groups[moves[pick].b].end());
        std::sort(ga.begin(), ga.end());
        groups.erase(groups.begin() + moves[pick].b);
      }
      return groups;
    };
    auto total = [&](const std::vector<std::vector<size_t>>& gs) {
      double t = 0;
      for (auto& g : gs) { auto& c = cost(g); if (!c) return 1e300; t += c->latency; }
      return t;
    };
    auto groups = descend(view.groups, nullptr);
    double bestTotal = total(groups);
    std::mt19937 rng(12345);
    for (int r = 1; r < restarts && !expired(); ++r) {
      auto cand = descend(view.groups, &rng);
      double t = total(cand);
      if (t < bestTotal - 1e-6) { bestTotal = t; groups = std::move(cand); }
    }

    // Order the groups topologically (smallest op id first among ready groups).
    std::vector<int> owner(n, -1);
    for (size_t gi = 0; gi < groups.size(); ++gi) for (size_t o : groups[gi]) owner[o] = gi;
    std::vector<std::set<int>> gsucc(groups.size());
    std::vector<int> indeg(groups.size(), 0);
    for (size_t i = 0; i < n; ++i)
      for (size_t v : succ[i])
        if (owner[i] != owner[v] && gsucc[owner[i]].insert(owner[v]).second) indeg[owner[v]]++;
    auto cmp = [&](int a, int b) { return groups[a].front() > groups[b].front(); };
    std::priority_queue<int, std::vector<int>, decltype(cmp)> ready(cmp);
    for (size_t gi = 0; gi < groups.size(); ++gi) if (!indeg[gi]) ready.push(gi);
    std::vector<std::vector<Operation*>> part;
    while (!ready.empty()) {
      int g = ready.top(); ready.pop();
      part.emplace_back();
      for (size_t o : groups[g]) part.back().push_back(view.byId[o]);
      for (int s : gsucc[g]) if (--indeg[s] == 0) ready.push(s);
    }
    if (part.size() != groups.size()) { getOperation().emitError("cyclic group graph"); return signalPassFailure(); }
    regroup(func, part);
  }
};

}  // namespace

std::unique_ptr<Pass> createFormGroupsPass() { return std::make_unique<FormGroupsPass>(); }
std::unique_ptr<Pass> createFuseGroupsPass() { return std::make_unique<FuseGroupsPass>(); }
std::unique_ptr<Pass> createSelectGranularityPass() { return std::make_unique<SelectGranularityPass>(); }

void registerSchedPasses() {
  PassRegistration<FormGroupsPass>();
  PassRegistration<FuseGroupsPass>();
  PassRegistration<SelectGranularityPass>();
}

}  // namespace mlsys::sched
