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

#include "csrmm_count_kernel.h"
#include "csrmm_fill_kernel.h"

extern "C" __global__ __aicore__ void csrmm_count(
    GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR bIndptr, GM_ADDR bIndices,
    GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR counts, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    CsrMmCountKernel op;
    op.Init(aIndptr, aIndices, bIndptr, bIndices, bandTable, groupOffsets,
            counts, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void csrmm_fill_i32_f32(
    GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR aWeights, GM_ADDR bIndptr,
    GM_ADDR bIndices, GM_ADDR bWeights, GM_ADDR cIndptr, GM_ADDR cIndices,
    GM_ADDR cWeights, GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    CsrMmFillKernel<int32_t, float> op;
    op.Init(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights, cIndptr,
            cIndices, cWeights, bandTable, groupOffsets, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void csrmm_fill_i32_f16(
    GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR aWeights, GM_ADDR bIndptr,
    GM_ADDR bIndices, GM_ADDR bWeights, GM_ADDR cIndptr, GM_ADDR cIndices,
    GM_ADDR cWeights, GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    CsrMmFillKernel<int32_t, half> op;
    op.Init(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights, cIndptr,
            cIndices, cWeights, bandTable, groupOffsets, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void csrmm_fill_i64_f32(
    GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR aWeights, GM_ADDR bIndptr,
    GM_ADDR bIndices, GM_ADDR bWeights, GM_ADDR cIndptr, GM_ADDR cIndices,
    GM_ADDR cWeights, GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    CsrMmFillKernel<int64_t, float> op;
    op.Init(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights, cIndptr,
            cIndices, cWeights, bandTable, groupOffsets, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void csrmm_fill_i64_f16(
    GM_ADDR aIndptr, GM_ADDR aIndices, GM_ADDR aWeights, GM_ADDR bIndptr,
    GM_ADDR bIndices, GM_ADDR bWeights, GM_ADDR cIndptr, GM_ADDR cIndices,
    GM_ADDR cWeights, GM_ADDR bandTable, GM_ADDR groupOffsets, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    CsrMmFillKernel<int64_t, half> op;
    op.Init(aIndptr, aIndices, aWeights, bIndptr, bIndices, bWeights, cIndptr,
            cIndices, cWeights, bandTable, groupOffsets, tiling, &pipe);
    op.Process();
}
