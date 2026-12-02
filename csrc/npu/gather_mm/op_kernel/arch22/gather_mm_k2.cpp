/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_mm_k2_kernel.h"
#include "gather_mm_k2.h"

namespace opsgnn {

void GatherMmK2(uint32_t blocks, aclrtStream stream, void* aData, void* bData,
                void* cData, void* seglenData, void* groupOffsetsData,
                void* idxAPermData, void* idxBPermData, void* idxCGroupData,
                uint32_t m, uint32_t k, uint32_t n, uint32_t numGroups,
                uint32_t nTile)
{
    gather_mm_k2<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(aData), static_cast<uint8_t*>(bData),
        static_cast<uint8_t*>(cData), static_cast<uint8_t*>(seglenData),
        static_cast<uint8_t*>(groupOffsetsData),
        static_cast<uint8_t*>(idxAPermData), static_cast<uint8_t*>(idxBPermData),
        static_cast<uint8_t*>(idxCGroupData), m, k, n, numGroups, nTile);
}

}  // namespace opsgnn
