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

// Shift the boundary array of a contiguous row range onto the current stream.
template <typename IdxT>
void LaunchCsrSliceRowsRange(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                             IdxT* outIndptr, uint32_t start, uint32_t numRows);

// First row-list pass: boundary prefix sum of the selected rows. `totalOut`
// receives the exact 64-bit entry count so the host can size the output
// without relying on a possibly wrapped index-typed prefix sum.
template <typename IdxT>
void LaunchCsrSliceRowsPrefix(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                              const IdxT* rows, IdxT* outIndptr, int64_t* totalOut,
                              uint32_t count, uint32_t numRows);

// Second row-list pass: copy the entries described by the boundary array.
template <typename IdxT>
void LaunchCsrSliceRowsCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                            const IdxT* indices, const IdxT* data, const IdxT* rows,
                            const IdxT* outIndptr, IdxT* outIndices, IdxT* outData,
                            uint32_t count, uint32_t numRows, uint32_t hasData);

}  // namespace opsgnn
