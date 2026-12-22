/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifdef OPSGNN_DAV_2201

#include "subgraph.h"
#include "subgraph_common.h"

#include "subgraph/op_kernel/arch22/subgraph.h"

#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <tuple>

#include <c10/core/DeviceGuard.h>
#include "tiling/platform/platform_ascendc.h"

namespace opsgnn {

namespace {

struct SubgraphPlan {
    SubgraphTilingData tiling{};
    uint32_t blocks = 1;
};

// Phase 0 builds the global int32 node map, phase 1 counts kept edges per
// selected row, phase 2 turns those counts into row offsets and the total edge
// count, and phase 3 scatters the kept destinations and original edge ids.
// Phase 4 is a single-block single-pass fallback for small subgraphs.
SubgraphPlan ComputeTiling(uint32_t num_nodes, uint32_t num_edges, uint32_t num_selected,
                           uint32_t phase, uint32_t line_elements, uint32_t cores)
{
    if (cores == 0) {
        cores = 1;
    }
    uint32_t blocks = 1;
    if (phase == 0 && num_nodes >= 65536) {
        blocks = cores;
    } else if (phase == 1) {
        const uint32_t groups = (num_selected + line_elements - 1) / line_elements;
        blocks = std::min(cores, std::max<uint32_t>(1, groups));
    } else if (phase == 3) {
        blocks = cores;
    }

    SubgraphPlan plan{};
    plan.blocks = blocks;
    plan.tiling.numNodes = num_nodes;
    plan.tiling.numEdges = num_edges;
    plan.tiling.subsetSize = num_selected;
    plan.tiling.phase = phase;
    return plan;
}

void LaunchSubgraphA2Phases(const SubgraphPrepared& prep,
                            torch::Tensor& mapping,
                            torch::Tensor& out_rowptr,
                            torch::Tensor& out_col,
                            torch::Tensor& out_eid,
                            torch::Tensor& out_count)
{
    const auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr, kSubgraphApi, ": platform information unavailable");
    uint32_t cores = platform->GetCoreNumAiv();
    if (cores == 0) {
        cores = 1;
    }

    const uint32_t n32 = static_cast<uint32_t>(prep.num_nodes);
    const uint32_t e32 = static_cast<uint32_t>(prep.num_edges);
    const uint32_t q32 = static_cast<uint32_t>(prep.num_selected);
    const bool wide_index = prep.rowptr.scalar_type() == at::kLong;
    // A 64-byte cache line holds 16 int32 or 8 int64 entries. Row counts and
    // output edges are partitioned on full cache lines so concurrent AIVs never
    // dirty the same line.
    const uint32_t line_elements = wide_index ? 8 : 16;

    const auto launch = [&](uint32_t phase) {
        const SubgraphPlan plan = ComputeTiling(n32, e32, q32, phase, line_elements, cores);
        const aclrtStream stream = SubgraphStream(prep.device_index);
        LaunchSubgraph(prep.rowptr.data_ptr(), prep.col.data_ptr(), prep.nodes.data_ptr(),
                       mapping.data_ptr(), out_rowptr.data_ptr(), out_col.data_ptr(),
                       out_eid.data_ptr(), out_count.data_ptr(), wide_index, plan.tiling,
                       plan.blocks, stream);
    };

    const uint64_t expansion =
        static_cast<uint64_t>(prep.num_edges) * static_cast<uint64_t>(prep.num_selected) /
        static_cast<uint64_t>(std::max<int64_t>(1, prep.num_nodes));
    const bool parallel = prep.num_selected >= 1024 && expansion >= 16384;
    // For q <= 65536 and n <= 65536 every AIV can build the node map in UB and
    // the global map phase is unnecessary.
    const bool local_sparse_map =
        prep.num_selected > 0 && prep.num_selected <= 65536 && prep.num_nodes <= 65536;
    if (!parallel) {
        launch(4);
        return;
    }
    const uint32_t first_phase = local_sparse_map ? 1 : 0;
    for (uint32_t phase = first_phase; phase < 4; ++phase) {
        launch(phase);
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> subgraph_npu(
    const torch::Tensor& rowptr,
    const torch::Tensor& col,
    const torch::Tensor& nodes)
{
    const c10::DeviceGuard device_guard(rowptr.device());
    const SubgraphPrepared prep = PrepareSubgraphInputs(rowptr, col, nodes);
    if (prep.num_edges == 0 || prep.num_selected == 0) {
        return EmptySubgraphOutputs(prep);
    }
    auto out_rowptr = at::empty({prep.num_selected + 1}, prep.rowptr.options());
    auto out_col = at::empty({prep.num_edges}, prep.col.options());
    auto out_eid = at::empty({prep.num_edges}, prep.col.options());
    auto out_count = at::empty({1}, prep.rowptr.options());
    auto mapping = at::empty({prep.num_nodes}, prep.rowptr.options().dtype(at::kInt));
    LaunchSubgraphA2Phases(prep, mapping, out_rowptr, out_col, out_eid, out_count);
    return {out_rowptr, out_col, out_eid, out_count};
}

}  // namespace opsgnn

#endif  // OPSGNN_DAV_2201
