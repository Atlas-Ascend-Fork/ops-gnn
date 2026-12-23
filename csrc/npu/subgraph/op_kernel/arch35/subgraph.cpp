/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "simt_api/asc_simt.h"
#include "subgraph.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"
#include "tiling/platform/platform_ascendc.h"

#include "subgraph_kernel.h"

namespace opsgnn {

namespace subgraph_a35 {

template <class IndexT>
__attribute__((aiv)) __global__ __aicore__ void SubgraphStageKernel(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR nodes, GM_ADDR mapping, GM_ADDR out_rowptr,
    GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR out_count, GM_ADDR sums,
    uint32_t n, uint32_t q, uint32_t stage)
{
    asc_vf_call<SubgraphStage<IndexT>>(
        dim3(256), (__gm__ IndexT*)rowptr, (__gm__ IndexT*)col, (__gm__ IndexT*)nodes,
        (__gm__ int32_t*)mapping, (__gm__ IndexT*)out_rowptr, (__gm__ IndexT*)out_col,
        (__gm__ IndexT*)out_eid, (__gm__ IndexT*)out_count, (__gm__ IndexT*)sums,
        n, q, stage, GetBlockIdx(), GetBlockNum());
}

}  // namespace subgraph_a35

void LaunchSubgraph(const void* rowptr, const void* col, const void* nodes, void* mapping,
                    void* out_rowptr, void* out_col, void* out_eid, void* out_count,
                    void* sums, uint32_t n, uint32_t q, bool wide_index, bool thread_rows,
                    aclrtStream stream)
{
    static thread_local int32_t cached_device = -1;
    static thread_local uint32_t cached_cores = 0;
    int32_t device = -1;
    aclrtGetDevice(&device);
    if (cached_cores == 0 || device != cached_device) {
        auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
        cached_cores = platform != nullptr ? platform->GetCoreNumAiv() : 1;
        if (cached_cores == 0) {
            cached_cores = 1;
        }
        cached_device = device;
    }
    for (uint32_t stage = 0; stage < 6; ++stage) {
        const uint32_t blocks = stage == 4 ? 1 : cached_cores;
        const uint32_t encoded_stage = stage | (thread_rows ? 8u : 0u);
        if (wide_index) {
            subgraph_a35::SubgraphStageKernel<int64_t><<<blocks, nullptr, stream>>>(
                (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)nodes, (GM_ADDR)mapping,
                (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)out_count,
                (GM_ADDR)sums, n, q, encoded_stage);
        } else {
            subgraph_a35::SubgraphStageKernel<int32_t><<<blocks, nullptr, stream>>>(
                (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)nodes, (GM_ADDR)mapping,
                (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)out_count,
                (GM_ADDR)sums, n, q, encoded_stage);
        }
    }
}

}  // namespace opsgnn
