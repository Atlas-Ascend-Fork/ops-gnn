/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sample_adj.h"

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"

#include "sample_adj_kernel.h"

namespace opsgnn {

namespace {

template <typename IndexT>
__aicore__ inline void RunSampleAdj(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR idx, GM_ADDR row_len, GM_ADDR out_rowptr,
    GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR n_id, GM_ADDR tmp_target, GM_ADDR tmp_eid,
    GM_ADDR map, GM_ADDR seed_idx, GM_ADDR scratch, GM_ADDR stats,
    const SampleAdjTilingData& tiling)
{
    sample_adj::SampleAdjKernel<IndexT> op;
    op.Init(rowptr, col, idx, row_len, out_rowptr, out_col, out_eid, n_id,
            tmp_target, tmp_eid, map, seed_idx, scratch, stats, tiling);
    op.Process();
}

}  // namespace

extern "C" __global__ __aicore__ void SampleAdjEntryInt32(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR idx, GM_ADDR row_len, GM_ADDR out_rowptr,
    GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR n_id, GM_ADDR tmp_target, GM_ADDR tmp_eid,
    GM_ADDR map, GM_ADDR seed_idx, GM_ADDR scratch, GM_ADDR stats,
    SampleAdjTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSampleAdj<int32_t>(rowptr, col, idx, row_len, out_rowptr, out_col, out_eid, n_id,
                          tmp_target, tmp_eid, map, seed_idx, scratch, stats, tiling);
}

extern "C" __global__ __aicore__ void SampleAdjEntryInt64(
    GM_ADDR rowptr, GM_ADDR col, GM_ADDR idx, GM_ADDR row_len, GM_ADDR out_rowptr,
    GM_ADDR out_col, GM_ADDR out_eid, GM_ADDR n_id, GM_ADDR tmp_target, GM_ADDR tmp_eid,
    GM_ADDR map, GM_ADDR seed_idx, GM_ADDR scratch, GM_ADDR stats,
    SampleAdjTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    RunSampleAdj<int64_t>(rowptr, col, idx, row_len, out_rowptr, out_col, out_eid, n_id,
                          tmp_target, tmp_eid, map, seed_idx, scratch, stats, tiling);
}

void LaunchSampleAdj(const void* rowptr, const void* col, const void* idx,
                     void* row_len, void* out_rowptr, void* out_col, void* out_eid,
                     void* n_id, void* tmp_target, void* tmp_eid, void* map, void* seed_idx,
                     void* scratch, void* stats, const SampleAdjTilingData& tiling,
                     bool wide_index, uint32_t blocks, aclrtStream stream)
{
    if (wide_index) {
        SampleAdjEntryInt64<<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)idx, (GM_ADDR)row_len,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)n_id,
            (GM_ADDR)tmp_target, (GM_ADDR)tmp_eid, (GM_ADDR)map, (GM_ADDR)seed_idx,
            (GM_ADDR)scratch, (GM_ADDR)stats, tiling);
    } else {
        SampleAdjEntryInt32<<<blocks, nullptr, stream>>>(
            (GM_ADDR)rowptr, (GM_ADDR)col, (GM_ADDR)idx, (GM_ADDR)row_len,
            (GM_ADDR)out_rowptr, (GM_ADDR)out_col, (GM_ADDR)out_eid, (GM_ADDR)n_id,
            (GM_ADDR)tmp_target, (GM_ADDR)tmp_eid, (GM_ADDR)map, (GM_ADDR)seed_idx,
            (GM_ADDR)scratch, (GM_ADDR)stats, tiling);
    }
}

}  // namespace opsgnn
