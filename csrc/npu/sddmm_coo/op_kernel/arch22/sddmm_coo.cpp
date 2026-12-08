/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sddmm_coo_kernel.h"
#include "sddmm_coo.h"

extern "C" __global__ __aicore__ void sddmm_coo(GM_ADDR lhs, GM_ADDR rhs,
                                            GM_ADDR row, GM_ADDR col,
                                            GM_ADDR out, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    const __gm__ SddmmCooTilingData* tilingData =
        (const __gm__ SddmmCooTilingData*)tiling;
    if (tilingData->dtype == SDDMM_COO_DTYPE_FP32) {
        SddmmCooKernel<float> processor(&pipe);
        processor.Init(lhs, rhs, row, col, out, tilingData);
        processor.Process();
    } else {
        SddmmCooKernel<half> processor(&pipe);
        processor.Init(lhs, rhs, row, col, out, tilingData);
        processor.Process();
    }
}

namespace opsgnn {

void SddmmCoo(uint32_t blocks, aclrtStream stream, void* lhs, void* rhs,
              void* row, void* col, void* out, void* tiling)
{
    sddmm_coo<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(lhs), static_cast<uint8_t*>(rhs),
        static_cast<uint8_t*>(row), static_cast<uint8_t*>(col),
        static_cast<uint8_t*>(out), static_cast<uint8_t*>(tiling));
}

}  // namespace opsgnn
