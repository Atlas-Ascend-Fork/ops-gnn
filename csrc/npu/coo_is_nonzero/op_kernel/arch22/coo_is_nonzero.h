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

// Launch the A2/A3 COO edge-presence check on the current stream. Each query
// returns 1 for the first matching (row, col) edge and 0 for a miss.
// rowStride/colStride are 0 for a size-1 broadcast side and 1 otherwise.
void CooIsNonzero(const void* row, const void* col, const void* rows, const void* cols, void* out, int64_t nnz,
                  int64_t numQueries, int64_t rowStride, int64_t colStride, bool is64, aclrtStream stream);

}  // namespace opsgnn
