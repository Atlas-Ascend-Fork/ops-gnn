/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "subgraph.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"

#include "subgraph_kernel.h"
#include "subgraph_tiling.h"

namespace opsgnn {

template <typename IndexT>
__aicore__ inline void RunSubgraph(GM_ADDR rowptr, GM_ADDR col, GM_ADDR nodes,
                                   GM_ADDR mapping, GM_ADDR out_rowptr, GM_ADDR out_col,
                                   GM_ADDR out_eid, GM_ADDR out_count,
                                   SubgraphTilingData tiling)
{
    SubgraphKernel<IndexT> op;
    op.Init(rowptr, col, nodes, mapping, out_rowptr, out_col, out_eid, out_count,
            tiling.numNodes, tiling.numEdges, tiling.subsetSize, tiling.phase);
    op.Process();
}

__global__ __aicore__ void SubgraphEntryInt32(GM_ADDR rowptr, GM_ADDR col, GM_ADDR nodes,
                                              GM_ADDR mapping, GM_ADDR out_rowptr,
                                              GM_ADDR out_col, GM_ADDR out_eid,
                                              GM_ADDR out_count, SubgraphTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSubgraph<int32_t>(rowptr, col, nodes, mapping, out_rowptr, out_col, out_eid, out_count,
                         tiling);
}

__global__ __aicore__ void SubgraphEntryInt64(GM_ADDR rowptr, GM_ADDR col, GM_ADDR nodes,
                                              GM_ADDR mapping, GM_ADDR out_rowptr,
                                              GM_ADDR out_col, GM_ADDR out_eid,
                                              GM_ADDR out_count, SubgraphTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSubgraph<int64_t>(rowptr, col, nodes, mapping, out_rowptr, out_col, out_eid, out_count,
                         tiling);
}

void LaunchSubgraph(const void* rowptr, const void* col, const void* nodes, void* mapping,
                    void* out_rowptr, void* out_col, void* out_eid, void* out_count,
                    bool wide_index, const SubgraphTilingData& tiling, uint32_t blocks,
                    aclrtStream stream)
{
    if (wide_index) {
        SubgraphEntryInt64<<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)nodes, (GM_ADDR)mapping,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)out_count,
            tiling);
    } else {
        SubgraphEntryInt32<<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)nodes, (GM_ADDR)mapping,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)out_count,
            tiling);
    }
}

}  // namespace opsgnn
