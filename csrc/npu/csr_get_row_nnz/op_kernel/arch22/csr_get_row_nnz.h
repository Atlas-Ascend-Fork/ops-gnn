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

// Launch the row-count kernel on the current stream. `indptr` holds numRows + 1
// boundaries and `rows` count requested ids; both use the same 32/64-bit index
// type, selected by IdxT.
template <typename IdxT>
void LaunchCsrGetRowNnz(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                        const IdxT* rows, IdxT* out, uint32_t count, uint32_t numRows);

}  // namespace opsgnn
