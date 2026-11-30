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

#include <acl/acl.h>
#include <cstdint>

namespace opsgnn {

// Launch one block of the segmented product on the current stream.
//
// `leftData` holds the [rows, innerK] block row-major, `outData` the
// [rows, cols] result and `rightData` the [innerK, cols] block (row-major), or
// the [cols, innerK] block when `rightTransposed` is 1. The (mGrid, nGrid) grid
// is walked by `blocks == mGrid * nGrid` Cube blocks; `nTile`/`kTile` are the
// per-step tile sizes along the output column direction and the reduction.
void LaunchSegmentMm(uint32_t blocks, aclrtStream stream, void* leftData, void* rightData,
                     void* outData, uint32_t rows, uint32_t cols, uint32_t innerK,
                     uint32_t mGrid, uint32_t nGrid, uint32_t nTile, uint32_t kTile,
                     uint32_t rightTransposed);

}  // namespace opsgnn
