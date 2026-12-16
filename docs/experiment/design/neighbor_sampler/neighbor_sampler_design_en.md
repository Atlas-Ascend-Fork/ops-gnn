<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# neighbor_sampler Operator Design

## Goal and Semantics

`ops_gnn.neighbor_sampler` mirrors PyTorch Geometric's
`torch.ops.pyg.neighbor_sample`, the primitive behind
`torch_geometric.sampler.NeighborSampler`, for homogeneous multi-hop neighbor
sampling. It takes a CSR adjacency `(rowptr, col)`, seed nodes and per-hop
fanouts `num_neighbors`, and returns sampled local edges `(row, col)`, the
local-to-global node mapping `node`, optional original edge ids `edge_id`, and
per-hop sampled node/edge counts.

- Without replacement, neighbors are drawn with reservoir sampling; with
  replacement they are drawn uniformly with repetition. `-1` keeps the full
  neighborhood.
- Optional `edge_weight` performs proportional sampling over positive weights
  (CDF inverse transform with replacement, sequential remaining-weight CDF
  without replacement). The kernel scales each row by its maximum weight to
  prevent finite large-weight CDF overflow; FP64 weights are normalized per row
  in double precision on the host before FP32 conversion to avoid tiny-positive
  underflow. Without replacement and `count < population`, exactly `count`
  unique edges are returned, filling zero-weight edges after positive weights
  are exhausted; with replacement, zero-weight edges are never sampled.
- Optional `node_time` / `edge_time` filter neighbors under temporal constraints
  (`disjoint=True` and neighborhoods sorted by time are required), supporting
  `uniform` and `last` strategies.
- `disjoint=True` creates one independent subgraph per seed and emits
  `(batch_id, node_id)` pairs; `csc=True` swaps output endpoint orientation;
  `return_edge_id=False` omits original edge ids.

## Architecture

Only Ascend A2/A3 (`arch22` / `dav-2201`) is implemented:

- `csrc/npu/neighbor_sampler/op_host/neighbor_sampler.cpp` validates arguments,
  graph, seeds and optional tensors, allocates safe upper-bound output buffers,
  launches the single-AIV kernel on the current NPU stream, reads per-hop counts
  and narrows exact outputs.
- `csrc/npu/neighbor_sampler/op_kernel/arch22/neighbor_sampler_kernel.h` walks
  the frontier hop by hop, samples edges for each center node, and assigns dense
  local ids in first-seen order via a `mapper` table. Sequential execution on one
  block keeps insertion order and random output deterministic.
- xorshift32 draws are derived per center from `rng_seed`, hop and frontier
  position, so identical inputs and `rng_seed` reproduce the same result.
- Outputs are allocated using proven upper bounds, written with actual counts,
  and narrowed after a host synchronization. Output index tensors preserve input
  dtype and device.

## Validation

Tests live in `test/neighbor_sampler/arch22/`:

- `golden.py`: Python reference replica and RNG-independent semantic invariant
  checks.
- `test_neighbor_sampler.py`: int32/int64, multi-hop, replace/no-replace, `csc`,
  `disjoint`, weighted sampling, node/edge temporal sampling, duplicate seeds,
  empty graph/seeds/hops, non-contiguous inputs and invalid arguments.
- `benchmark_neighbor_sampler.py`: end-to-end latency benchmark on random graphs.
