#pragma once

#include "problem.h"
#include "solution.h"

namespace mlsys {

struct SubgraphEvaluation {
    bool valid = false;
    SubgraphLatency latency = -1.0;
    int64_t peak_live_bytes = 0;
};

// Evaluate a solution against a problem, returning total latency.
// Returns negative value on error (invalid solution).
TotalLatency Evaluate(const Problem& problem, const Solution& solution);

// Evaluates a single subgraph using the same simulation core as the full
// evaluator. `retained_inputs` are tensors kept resident from the previous
// subgraph and available to this subgraph if they are boundary inputs.
bool EvaluateSubgraph(const Problem& problem, const Subgraph& subgraph,
                      const std::vector<size_t>& retained_inputs,
                      SubgraphEvaluation* evaluation);

// Recomputes subgraph latencies in-place using the evaluator logic.
// Returns false if the solution is invalid.
bool RecomputeLatencies(const Problem& problem, Solution* solution,
                        TotalLatency* total_latency);

// Evaluates many candidate subgraphs of one problem without rebuilding the op graph
// each time (EvaluateSubgraph rebuilds it on every call).
class SubgraphEvaluator {
public:
    explicit SubgraphEvaluator(const Problem& problem);
    ~SubgraphEvaluator();
    bool Evaluate(const Subgraph& subgraph, const std::vector<size_t>& retained_inputs,
                  SubgraphEvaluation* evaluation) const;
    // True if the ops form a group the official rules allow: a connected sub-DAG that
    // shares one output shape (or is a [Pointwise, MatMul] pre-op chain).
    bool IsLegalGroup(const std::vector<size_t>& op_ids) const;

private:
    struct Impl;
    const Problem& problem_;
    Impl* impl_;
};

}  // namespace mlsys
