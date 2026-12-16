/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <c10/util/Optional.h>
#include <torch/extension.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace opsgnn {

struct NeighborSamplerOptions {
    std::vector<int64_t> num_neighbors;
    c10::optional<torch::Tensor> node_time;
    c10::optional<torch::Tensor> edge_time;
    c10::optional<torch::Tensor> seed_time;
    c10::optional<torch::Tensor> edge_weight;
    bool csc = false;
    bool replace = false;
    bool directed = true;
    bool disjoint = false;
    std::string temporal_strategy = "uniform";
    bool return_edge_id = true;
    int64_t rng_seed = 0;
};

using NeighborSamplerResult = std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
    c10::optional<torch::Tensor>, std::vector<int64_t>, std::vector<int64_t>>;

// PyG-compatible homogeneous multi-hop neighbor sampling on Ascend NPU.
// Returns (row, col, node, edge_id, num_sampled_nodes, num_sampled_edges).
NeighborSamplerResult NeighborSampler(const torch::Tensor& rowptr, const torch::Tensor& col,
                                      const torch::Tensor& seed,
                                      const NeighborSamplerOptions& options);

}  // namespace opsgnn
