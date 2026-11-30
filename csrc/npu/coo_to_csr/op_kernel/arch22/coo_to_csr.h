/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_COO_TO_CSR_H
#define OPS_GNN_COO_TO_CSR_H

#include <acl/acl.h>
#include <cstdint>

#include "coo_to_csr/op_kernel/arch22/coo_to_csr_tiling.h"

namespace opsgnn {

// Pass 1: per-AIV row histogram of `row` into `counts` (numRows entries) plus a
// two-word [min, max] reduction per AIV in `reduces`. `rowSplit` holds the
// blockNum + 1 boundaries of the current row band.
template <typename IdT>
void CooToCsrCount(uint32_t blocks, aclrtStream stream, const IdT* row, uint32_t* counts,
                   uint32_t* reduces, uint32_t* rowSplit, CooToCsrTilingData tiling);

// Pass 2: stable scatter of `col`/`data` into CSR order using the scanned
// `indptr` as the per-row cursor. `data` may be null when hasData is 0, in which
// case the kernel writes the global edge id.
template <typename IdT>
void CooToCsrScatter(uint32_t blocks, aclrtStream stream, const IdT* row, const IdT* col,
                     const IdT* data, const IdT* indptr, IdT* outIndices, IdT* outData,
                     uint32_t* rowSplit, CooToCsrTilingData tiling);

}  // namespace opsgnn

#endif  // OPS_GNN_COO_TO_CSR_H
