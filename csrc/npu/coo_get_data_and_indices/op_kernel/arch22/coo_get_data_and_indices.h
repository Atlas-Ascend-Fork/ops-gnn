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

// Per-block scratch slot, in int32 words. One 64-byte cache line per block: AIV
// scalar GM stores from different cores are not coherent within one line, so a
// packed per-block count would lose entries nondeterministically.
constexpr uint32_t kCooGetDataAndIndicesScratchStride = 16;

// A2/A3 COO multi-match lookup. The grid is sized by the Q x E comparison
// volume (capped by Q, since a block must own at least one query). The output
// length is data dependent, so it runs in two passes: `Count` writes one
// per-block match count, the host turns those counts into block offsets, and
// `Scatter` writes every match at its offset. A size-1 rows/cols side broadcasts
// (stride 0); duplicates keep COO order.
uint32_t CooGetDataAndIndicesBlockCount(int64_t numQueries, int64_t nnz);

void CooGetDataAndIndicesCount(const void* row, const void* col, const void* rows, const void* cols, void* partial,
                               int64_t nnz, int64_t numQueries, int64_t rowStride, int64_t colStride, bool is64,
                               aclrtStream stream);

void CooGetDataAndIndicesScatter(const void* row, const void* col, const void* data, const void* rows,
                                 const void* cols, void* outRows, void* outCols, void* outData, const void* offsets,
                                 int64_t nnz, int64_t numQueries, int64_t rowStride, int64_t colStride,
                                 int32_t hasData, int64_t total, bool is64, aclrtStream stream);

}  // namespace opsgnn
