/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "csrmm_kernel.h"
#include "csrmm.h"

namespace opsgnn {

void CsrmmCount(uint32_t blocks, aclrtStream stream, void* aIndptr,
                void* aIndices, void* bIndptr, void* bIndices,
                void* bandTable, void* groupOffsets, void* counts,
                void* tiling)
{
    csrmm_count<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(aIndptr), static_cast<uint8_t*>(aIndices),
        static_cast<uint8_t*>(bIndptr), static_cast<uint8_t*>(bIndices),
        static_cast<uint8_t*>(bandTable), static_cast<uint8_t*>(groupOffsets),
        static_cast<uint8_t*>(counts), static_cast<uint8_t*>(tiling));
}

void CsrmmFill(uint32_t blocks, aclrtStream stream, bool isFp16, bool outId64,
               void* aIndptr, void* aIndices, void* aWeights, void* bIndptr,
               void* bIndices, void* bWeights, void* cIndptr, void* cIndices,
               void* cWeights, void* bandTable, void* groupOffsets,
               void* tiling)
{
    if (outId64) {
        if (isFp16) {
            csrmm_fill_i64_f16<<<blocks, nullptr, stream>>>(
                static_cast<uint8_t*>(aIndptr), static_cast<uint8_t*>(aIndices),
                static_cast<uint8_t*>(aWeights),
                static_cast<uint8_t*>(bIndptr), static_cast<uint8_t*>(bIndices),
                static_cast<uint8_t*>(bWeights),
                static_cast<uint8_t*>(cIndptr), static_cast<uint8_t*>(cIndices),
                static_cast<uint8_t*>(cWeights),
                static_cast<uint8_t*>(bandTable),
                static_cast<uint8_t*>(groupOffsets), static_cast<uint8_t*>(tiling));
        } else {
            csrmm_fill_i64_f32<<<blocks, nullptr, stream>>>(
                static_cast<uint8_t*>(aIndptr), static_cast<uint8_t*>(aIndices),
                static_cast<uint8_t*>(aWeights),
                static_cast<uint8_t*>(bIndptr), static_cast<uint8_t*>(bIndices),
                static_cast<uint8_t*>(bWeights),
                static_cast<uint8_t*>(cIndptr), static_cast<uint8_t*>(cIndices),
                static_cast<uint8_t*>(cWeights),
                static_cast<uint8_t*>(bandTable),
                static_cast<uint8_t*>(groupOffsets), static_cast<uint8_t*>(tiling));
        }
    } else if (isFp16) {
        csrmm_fill_i32_f16<<<blocks, nullptr, stream>>>(
            static_cast<uint8_t*>(aIndptr), static_cast<uint8_t*>(aIndices),
            static_cast<uint8_t*>(aWeights), static_cast<uint8_t*>(bIndptr),
            static_cast<uint8_t*>(bIndices), static_cast<uint8_t*>(bWeights),
            static_cast<uint8_t*>(cIndptr), static_cast<uint8_t*>(cIndices),
            static_cast<uint8_t*>(cWeights), static_cast<uint8_t*>(bandTable),
            static_cast<uint8_t*>(groupOffsets), static_cast<uint8_t*>(tiling));
    } else {
        csrmm_fill_i32_f32<<<blocks, nullptr, stream>>>(
            static_cast<uint8_t*>(aIndptr), static_cast<uint8_t*>(aIndices),
            static_cast<uint8_t*>(aWeights), static_cast<uint8_t*>(bIndptr),
            static_cast<uint8_t*>(bIndices), static_cast<uint8_t*>(bWeights),
            static_cast<uint8_t*>(cIndptr), static_cast<uint8_t*>(cIndices),
            static_cast<uint8_t*>(cWeights), static_cast<uint8_t*>(bandTable),
            static_cast<uint8_t*>(groupOffsets), static_cast<uint8_t*>(tiling));
    }
}

}  // namespace opsgnn
