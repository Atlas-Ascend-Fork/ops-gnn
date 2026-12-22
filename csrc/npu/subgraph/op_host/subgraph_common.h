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

#include <acl/acl.h>
#include <climits>
#include <cstdint>
#include <tuple>

#include <torch/extension.h>

#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace opsgnn {

constexpr int64_t kSubgraphMaxExtent = static_cast<int64_t>(INT32_MAX);
constexpr const char* kSubgraphApi = "subgraph";

// Contiguous NPU views of one `subgraph` call plus the resolved graph extents.
struct SubgraphPrepared {
    c10::DeviceIndex device_index = 0;
    torch::Tensor rowptr;
    torch::Tensor col;
    torch::Tensor nodes;
    int64_t num_nodes = 0;
    int64_t num_edges = 0;
    int64_t num_selected = 0;
};

// Flush torch_npu's deferred task queue before launching directly on the
// underlying ACL stream.
inline aclrtStream SubgraphStream(c10::DeviceIndex device_index)
{
    aclrtStream stream = c10_npu::getCurrentNPUStream(device_index).stream(true);
    TORCH_CHECK(stream != nullptr, kSubgraphApi, ": a valid current NPU stream is required");
    return stream;
}

inline bool IsSubgraphIndexDtype(const torch::Tensor& tensor)
{
    return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong;
}

inline void CheckSubgraphVector(const torch::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), kSubgraphApi, ": ", name, " must be defined");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, kSubgraphApi, ": ", name,
                " must be an NPU tensor");
    TORCH_CHECK(tensor.dim() == 1, kSubgraphApi, ": ", name, " must be one-dimensional");
    TORCH_CHECK(IsSubgraphIndexDtype(tensor), kSubgraphApi, ": ", name,
                " must have dtype int32 or int64");
}

inline torch::Tensor AsSubgraphContiguous(const torch::Tensor& tensor)
{
    return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

inline SubgraphPrepared PrepareSubgraphInputs(const torch::Tensor& rowptr,
                                              const torch::Tensor& col,
                                              const torch::Tensor& nodes)
{
    CheckSubgraphVector(rowptr, "rowptr");
    CheckSubgraphVector(col, "col");
    CheckSubgraphVector(nodes, "nodes");
    TORCH_CHECK(col.device() == rowptr.device() && nodes.device() == rowptr.device(),
                kSubgraphApi, ": rowptr, col and nodes must share one NPU device");
    TORCH_CHECK(col.scalar_type() == rowptr.scalar_type() &&
                    nodes.scalar_type() == rowptr.scalar_type(),
                kSubgraphApi, ": rowptr, col and nodes must have the same dtype");
    TORCH_CHECK(rowptr.numel() >= 1, kSubgraphApi,
                ": rowptr must contain at least one element");

    SubgraphPrepared prep;
    prep.device_index = rowptr.device().index();
    prep.rowptr = AsSubgraphContiguous(rowptr);
    prep.col = AsSubgraphContiguous(col);
    prep.nodes = AsSubgraphContiguous(nodes);
    prep.num_nodes = prep.rowptr.numel() - 1;
    prep.num_edges = prep.col.numel();
    prep.num_selected = prep.nodes.numel();
    TORCH_CHECK(prep.num_nodes <= kSubgraphMaxExtent && prep.num_edges <= kSubgraphMaxExtent &&
                    prep.num_selected <= kSubgraphMaxExtent,
                kSubgraphApi, ": node, edge and selected-node counts must not exceed ",
                kSubgraphMaxExtent);
    return prep;
}

inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
EmptySubgraphOutputs(const SubgraphPrepared& prep)
{
    auto empty = at::empty({0}, prep.col.options());
    return {at::zeros({prep.num_selected + 1}, prep.rowptr.options()), empty, empty,
            at::zeros({1}, prep.rowptr.options())};
}

}  // namespace opsgnn
