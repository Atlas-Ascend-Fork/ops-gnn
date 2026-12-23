/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sample/op_kernel/common/sample_launch.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "tiling/platform/platform_ascendc.h"

#include "sample_kernel.h"

namespace opsgnn {

namespace sample_a35 {

template <class I>
__attribute__((aiv)) __global__ __aicore__ void SampleStageKernel(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR subset, GM_ADDR out,
    uint32_t num_nodes, uint32_t num_edges, uint32_t num_rows,
    uint32_t num_neighbors, uint32_t has_subset, uint32_t seed)
{
    asc_vf_call<SampleStage<I>>(
        dim3(256), (__gm__ I*)rowptr, (__gm__ I*)col, (__gm__ I*)subset,
        (__gm__ I*)out, num_nodes, num_edges, num_rows, num_neighbors,
        has_subset, seed, GetBlockIdx(), GetBlockNum());
}

}  // namespace sample_a35

void LaunchSample(const void* rowptr, const void* col, const void* subset, void* out,
                  uint32_t num_nodes, uint32_t num_edges, uint32_t num_rows,
                  uint32_t num_neighbors, bool has_subset, uint32_t seed,
                  bool wide_index, uint32_t blocks, aclrtStream stream)
{
    const uint32_t subset_flag = has_subset ? 1u : 0u;
    if (wide_index) {
        sample_a35::SampleStageKernel<int64_t><<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)subset, (GM_ADDR)out,
            num_nodes, num_edges, num_rows, num_neighbors, subset_flag, seed);
    } else {
        sample_a35::SampleStageKernel<int32_t><<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)subset, (GM_ADDR)out,
            num_nodes, num_edges, num_rows, num_neighbors, subset_flag, seed);
    }
}

}  // namespace opsgnn
