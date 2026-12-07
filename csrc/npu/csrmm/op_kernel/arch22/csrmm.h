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

// Pass 1: per-row union size count.
void CsrmmCount(uint32_t blocks, aclrtStream stream, void* aIndptr,
                void* aIndices, void* bIndptr, void* bIndices,
                void* bandTable, void* groupOffsets, void* counts,
                void* tiling);

// Pass 2: fill output indices/weights (dispatching on value/index dtype).
void CsrmmFill(uint32_t blocks, aclrtStream stream, bool isFp16, bool outId64,
               void* aIndptr, void* aIndices, void* aWeights, void* bIndptr,
               void* bIndices, void* bWeights, void* cIndptr, void* cIndices,
               void* cWeights, void* bandTable, void* groupOffsets,
               void* tiling);

}  // namespace opsgnn
