/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_mm_writeback_aiv_kernel.h"
#include "gather_mm_writeback_aiv.h"

namespace opsgnn {

void GatherMmWritebackAiv(uint32_t blocks, aclrtStream stream, void* cWsData,
                          void* cData, void* rowPermData, uint32_t m,
                          uint32_t n)
{
    gather_mm_writeback_aiv<<<blocks, nullptr, stream>>>(
        static_cast<uint8_t*>(cWsData), static_cast<uint8_t*>(cData),
        static_cast<uint8_t*>(rowPermData), m, n);
}

}  // namespace opsgnn
