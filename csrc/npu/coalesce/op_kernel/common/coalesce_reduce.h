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

// Reduce codes mirror the Python interface (sum/mean/min/max). The codes are
// part of the Host/Kernel protocol of both architecture builds, so they live in
// one header instead of being duplicated per architecture.
enum CoalesceReduce : uint32_t {
    kCoalesceSum = 0,
    kCoalesceMean = 1,
    kCoalesceMin = 2,
    kCoalesceMax = 3,
};

} // namespace opsgnn
