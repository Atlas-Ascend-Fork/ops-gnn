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

// Runtime compare selectors, mirroring the DGL BinaryElewise L variants.
enum BinaryElewiseOp : uint32_t {
    kBinaryLt = 0,
    kBinaryGt = 1,
    kBinaryLe = 2,
    kBinaryGe = 3,
    kBinaryEq = 4,
    kBinaryNe = 5,
};

enum BinaryElewiseDtype : uint32_t {
    kBinaryInt32 = 0,
    kBinaryInt64 = 1,
};

// arch22-private Host/Kernel protocol for
// dst[i] = (lhs[i] <op> scalar) ? 1 : 0, in the element dtype of lhs.
// `scalar` is truncated to the element dtype inside the kernel, matching the
// DGL implementation. Rebuild Host and kernel together on any change.
struct BinaryElewiseTiling {
    uint64_t n;            // number of elements
    int64_t scalar;        // compare scalar before dtype truncation
    uint32_t usedBlockNum; // AIV blocks requested by the Host
};

}  // namespace opsgnn
