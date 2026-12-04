/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "update_grad_minmax_kernel.h"
#include "update_grad_minmax.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 220
#error "arch22/update_grad_minmax.cpp must be compiled for dav-2201 (A2/A3)"
#endif

namespace opsgnn {

void UpdateGradMinMax(void* feat, void* idx, void* idxEtype, void* out,
                      const UpdateGradMinMaxTilingData& tiling, bool idxIsInt64, aclrtStream stream)
{
    if (idxIsInt64) {
        update_grad_minmax_kernel_i64<<<tiling.activeCoreNum, nullptr, stream>>>(
            static_cast<float*>(feat), static_cast<int64_t*>(idx), static_cast<int64_t*>(idxEtype),
            static_cast<float*>(out), tiling);
        return;
    }
    update_grad_minmax_kernel_i32<<<tiling.activeCoreNum, nullptr, stream>>>(
        static_cast<float*>(feat), static_cast<int32_t*>(idx), static_cast<int32_t*>(idxEtype),
        static_cast<float*>(out), tiling);
}

}  // namespace opsgnn
