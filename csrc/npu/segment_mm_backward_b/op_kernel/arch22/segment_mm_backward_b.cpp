/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "segment_mm_backward_b/op_kernel/arch22/segment_mm_backward_b_kernel.h"
#include "segment_mm_backward_b/op_kernel/arch22/segment_mm_backward_b.h"

namespace opsgnn {

void LaunchSegmentMmBackwardB(uint32_t blocks, aclrtStream stream, void* leftData,
                              void* rightData, void* outData, uint32_t rows, uint32_t cols,
                              uint32_t innerK, uint32_t mGrid, uint32_t nGrid, uint32_t nTile,
                              uint32_t kTile)
{
    // The gradient consumes its left operand transposed ([innerK, rows]) and its
    // right operand row-major ([innerK, cols]).
    segment_mm_backward_b<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(leftData), static_cast<uint8_t*>(rightData),
        static_cast<uint8_t*>(outData), rows, cols, innerK, mGrid, nGrid, nTile, kTile, 1U, 0U);
}

}  // namespace opsgnn
