# MLSys 2026 Track A — DAG Scheduler, rebuilt on MLIR

MLIR-based rewrite of [y00628/mlsys-dag-scheduler](https://github.com/y00628/mlsys-dag-scheduler).
The problem (a DAG of `MatMul`/`Pointwise` ops over 2-D tensors, scheduled into fused subgraphs with a
tile granularity, minimizing roofline latency) is now expressed as IR and solved by passes.

## Design

| Piece | Where |
|---|---|
| `sched` dialect: `sched.matmul`, `sched.pointwise`, `sched.group` (fused subgraph + `granularity = [w,h,k]`), `sched.yield` | `mlir/include/Sched/SchedOps.td`, `mlir/lib/Sched.cpp` |
| Problem JSON → IR, IR → Problem, IR → solution JSON | `mlir/lib/Convert.cpp` |
| Cost oracle (best tile granularity per group, via the original tile-level evaluator) | `mlir/lib/Cost.cpp` |
| Passes `sched-form-groups`, `sched-fuse-groups`, `sched-select-granularity` | `mlir/lib/Passes.cpp` |
| Tools `mlsys-mlir` (JSON in/out) and `sched-opt` (`mlir-opt`-style driver) | `mlir/tools/` |

Tensors are `tensor<HxWxf32>` (shape = [height, width]); hardware parameters live as module attributes.
The IR is self-contained: ids are stored as attributes, so `.mlir` files round-trip through `sched-opt`.

`sched-fuse-groups` merges connected groups while the evaluator-measured latency drops. A merge must keep the
group set convex and pass the evaluator's legality rules (connected via data edges, one shared output shape or a
[Pointwise, MatMul] pre-op pair). It runs one steepest descent plus randomized restarts that share a cost cache,
under a time budget (`time-budget`, default 60 s). `sched-select-granularity` picks tile sizes `[w,h,k]`; the
optional `grid-step` option adds a dense grid of tile sizes, which is what moves the memory-bound benchmark.
Tile traversal order (`traversal=true`) is supported in the IR and search but off by default: it is slow and gave
at most 0.4% on mlsys-2026-5 and nothing elsewhere. `tensors_to_retain` is not modelled: the evaluator needs the
whole tensor resident, and no intermediate tensor of the released benchmarks fits in fast memory where it would help.

`mlsys-mlir` uses the dense grid (`grid-step=32`, 16 restarts) for problems of up to 32 ops and the sparse
default for larger ones; override with `--pipeline=...`.

## Build

```bash
brew install llvm cmake ninja
cmake -B build-mlir -G Ninja -DCMAKE_PREFIX_PATH=$(brew --prefix llvm) -DCMAKE_BUILD_TYPE=Release
ninja -C build-mlir
```
Also needs `third_party/json.hpp` (nlohmann/json single header) and the benchmarks in `benchmarks/`.

## Run

```bash
./build-mlir/mlsys-mlir benchmarks/mlsys-2026-5.json out.json --emit-ir=out.mlir
./build-mlir/sched-opt mlir/test/smoke.mlir -sched-form-groups -sched-fuse-groups -sched-select-granularity
```

## Results (total latency, lower is better)

| Benchmark | Baseline (no fusion) | Original solver best | This MLIR pipeline | Time |
|---|---:|---:|---:|---:|
| mlsys-2026-1  | 471,500.80 | 400,000 | 400,000 | 2 s |
| mlsys-2026-5  | 1,013,623.47 | 650,528 | **569,786** (-12.4%) | 3 s |
| mlsys-2026-9  | 167,530,987.52 | 164,506,000 | 164,838,000 | 61 s |
| mlsys-2026-13 | 166,414,742.80 | 166,403,000 | 166,402,000 | 50 s |
| mlsys-2026-17 | 46,441,850.88 | 46,338,000 | 46,326,400 | 34 s |

All outputs validated by the evaluator (`RecomputeLatencies`). Benchmarks 1, 13 and 17 sit at the compute-only lower
bound, and 9 is within 0.2% of it; only mlsys-2026-5 (memory-bound, fast memory 30k vs tensors up to 524k) has headroom.
With `grid-step=16` mlsys-2026-5 reaches 546,347 in about 90 s (`--pipeline="sched-form-groups,sched-fuse-groups{restarts=16 grid-step=16},sched-select-granularity{grid-step=16}"`).

## License

Apache-2.0
