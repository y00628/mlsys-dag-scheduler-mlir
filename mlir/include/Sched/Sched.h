#pragma once
// Public API of the sched MLIR layer: import/export, cost oracle, passes.

#include <optional>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/Pass.h"

#include "../../../source/problem.h"
#include "../../../source/solution.h"

namespace mlsys::sched {

// Problem JSON structs <-> IR.
mlir::OwningOpRef<mlir::ModuleOp> importProblem(mlir::MLIRContext& ctx,
                                                const Problem& problem);
// Rebuilds the Problem purely from the IR (tensor/op ids live in attributes).
Problem extractProblem(mlir::ModuleOp module);
// Reads sched.group ops (in IR order) into a Solution.
Solution exportSolution(mlir::ModuleOp module);

// Cost oracle: best tile granularity + latency for a fused group of ops.
struct GroupCost {
  Granularity granularity;
  double latency;
  std::optional<std::vector<int64_t>> traversal;  // tile visiting order; nullopt = row-major
};
struct SearchOptions {
  bool traversal = false;     // also try column-major and snake tile orders
  int64_t gridStep = 0;       // >0: add every multiple of gridStep as a w/h/k candidate
  int64_t maxGridSteps = 20000;  // skip candidates needing more tile steps than this (slow, never optimal)
  int64_t refineStep = 0;     // >0: hill-climb around the best candidate, step halving down to 4
};
std::optional<GroupCost> bestGroupCost(const Problem& problem,
                                       const std::vector<size_t>& op_ids,
                                       const SearchOptions& opts = {});

// Rebuild the func body so each element of `partition` becomes one sched.group.
// Partition entries must be in a valid topological order of the group DAG.
void regroup(mlir::func::FuncOp func,
             const std::vector<std::vector<mlir::Operation*>>& partition);

// Passes.
std::unique_ptr<mlir::Pass> createFormGroupsPass();
std::unique_ptr<mlir::Pass> createFuseGroupsPass();
std::unique_ptr<mlir::Pass> createSelectGranularityPass();
void registerSchedPasses();

}  // namespace mlsys::sched
