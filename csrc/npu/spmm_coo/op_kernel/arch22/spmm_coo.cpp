/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spmm_coo_kernel.h"
#include "spmm_coo.h"

namespace opsgnn {

void SpmmCoo(uint32_t blocks, aclrtStream stream, void* lhs, void* rhs,
             void* indptr, void* indices, void* edgeIds, void* out, void* argX,
             void* argY, void* tiling)
{
    spmm_coo<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(lhs), static_cast<uint8_t*>(rhs),
        static_cast<uint8_t*>(indptr), static_cast<uint8_t*>(indices),
        static_cast<uint8_t*>(edgeIds), static_cast<uint8_t*>(out),
        static_cast<uint8_t*>(argX), static_cast<uint8_t*>(argY),
        static_cast<uint8_t*>(tiling));
}

}  // namespace opsgnn
