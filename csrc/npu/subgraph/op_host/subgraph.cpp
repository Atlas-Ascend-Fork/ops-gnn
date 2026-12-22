/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPSGNN_DAV_2201

#include "subgraph.h"
#include "subgraph_common.h"

#include "subgraph/op_kernel/arch35/subgraph.h"

#include <acl/acl.h>
#include <cstdint>
#include <tuple>

#include <c10/core/DeviceGuard.h>

namespace opsgnn {

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> subgraph_npu(
    const torch::Tensor& rowptr,
    const torch::Tensor& col,
    const torch::Tensor& nodes)
{
    const c10::DeviceGuard device_guard(rowptr.device());
    const SubgraphPrepared prep = PrepareSubgraphInputs(rowptr, col, nodes);
    const int64_t n = prep.num_nodes;
    const int64_t e = prep.num_edges;
    const int64_t q = prep.num_selected;
    if (e == 0 || q == 0) {
        return EmptySubgraphOutputs(prep);
    }

    auto out_rowptr = at::empty({q + 1}, prep.rowptr.options());
    auto out_col = at::empty({e}, prep.col.options());
    auto out_eid = at::empty({e}, prep.col.options());
    auto out_count = at::empty({1}, prep.rowptr.options());
    // Ascend 950 has no UB-resident int16 mapping shortcut; the mapping is
    // always int32 over all n nodes and the child sums hold one value per
    // 256-row chunk.
    auto mapping = at::empty({n}, prep.rowptr.options().dtype(at::kInt));
    auto sums = at::empty({(q + 255) / 256}, prep.rowptr.options());

    const aclrtStream stream = SubgraphStream(prep.device_index);
    LaunchSubgraph(prep.rowptr.data_ptr(), prep.col.data_ptr(), prep.nodes.data_ptr(),
                   mapping.data_ptr(), out_rowptr.data_ptr(), out_col.data_ptr(),
                   out_eid.data_ptr(), out_count.data_ptr(), sums.data_ptr(),
                   static_cast<uint32_t>(n), static_cast<uint32_t>(q),
                   prep.rowptr.scalar_type() == at::kLong,
                   e <= 16 * n, stream);
    return {out_rowptr, out_col, out_eid, out_count};
}

}  // namespace opsgnn

#endif  // OPSGNN_DAV_2201
