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

// Expand the row ids of an (N, M) CSR matrix on the current NPU stream.
// `indptr` holds numRows + 1 boundaries and `row` receives one row id per stored
// entry. Both use the 32/64-bit index type selected by IdT. The Host validates
// the boundaries before calling.
template <typename IdT>
void LaunchCsrToCoo(aclrtStream stream, const IdT* indptr, IdT* row, int64_t numRows,
                    int64_t nnz);

// Place every stored entry at the destination slot carried by `data`:
// row[data[e]] = row(e), col[data[e]] = indices[e]. `data` must be a permutation
// of [0, nnz); entries that point outside that range are skipped and leave a
// sentinel that the Host turns into an error.
template <typename IdT>
void LaunchCsrToCooDataAsOrder(aclrtStream stream, const IdT* indptr, const IdT* indices,
                               const IdT* data, IdT* row, IdT* col, int64_t numRows, int64_t nnz);

}  // namespace opsgnn
