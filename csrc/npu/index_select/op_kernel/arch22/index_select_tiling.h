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
#include <cstdint>

namespace opsgnn {

// Element types supported by DGL's Ascend IndexSelect. Only these four are
// dispatched by ATEN_DTYPE_SWITCH, so half/bfloat16 are intentionally absent.
enum IndexSelectDataDtype : uint32_t {
    kIndexSelectDataInt32 = 0,
    kIndexSelectDataInt64 = 1,
    kIndexSelectDataFloat32 = 2,
    kIndexSelectDataFloat64 = 3,
};

// DGL dispatches IdArray through ATEN_ID_TYPE_SWITCH: int32 or int64 only.
enum IndexSelectIndexDtype : uint32_t {
    kIndexSelectIndexInt32 = 0,
    kIndexSelectIndexInt64 = 1,
};

// arch22-private Host/Kernel protocol for
// dst[i] = src[index[i]], with a flat source of `srcRows` elements.
// DGL passes `n` through a device buffer and launches a single block; here the
// tiling is a kernel argument and the grid spreads over all AIV cores.
// Rebuild Host and kernel together on any change.
struct IndexSelectTiling {
    uint64_t n;            // number of output elements (== index length)
    uint64_t srcRows;      // flat source element count, for buffer metadata
    uint32_t usedBlockNum; // AIV blocks requested by the Host
};

}  // namespace opsgnn
