/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_COO_TO_CSR_LAUNCH_H
#define OPS_GNN_COO_TO_CSR_LAUNCH_H

#include <acl/acl.h>
#include <cstdint>

#include "coo_to_csr/op_kernel/common/coo_to_csr_tiling.h"

namespace opsgnn {

// Pass 1: per-row histogram of `row` into `counts` (numRows entries) plus a
// two-word [min, max] reduction per AIV in `reduces`. `rowSplit` holds the
// blockNum + 1 boundaries of the current row band.
//
// arch22 and arch35 both own one disjoint row range per AIV and publish that
// range's histogram slice, so no buffer is cleared and no cross-block atomic is
// needed; arch35 skips the min/max tracking and publishes the empty sentinel.
template <typename IdT>
void CooToCsrCount(uint32_t blocks, aclrtStream stream, const IdT* row, uint32_t* counts,
                   uint32_t* reduces, uint32_t* rowSplit, CooToCsrTilingData tiling);

// Pass 2: stable scatter of `col`/`data` into CSR order using the scanned
// `indptr` as the per-row start. `data` may be null when hasData is 0, in which
// case the kernel writes the global edge id.
//
// `laneSplit` is the arch35 lane workspace (lanes * bandRows entries of the
// index dtype), allocated once per conversion and shared by all bands; arch22
// ignores it. It is `void*` because the element width follows the index dtype of
// the launch. The band size and row count travel in `tiling.bandRows`.
template <typename IdT>
void CooToCsrScatter(uint32_t blocks, aclrtStream stream, const IdT* row, const IdT* col,
                     const IdT* data, const IdT* indptr, IdT* outIndices, IdT* outData,
                     uint32_t* rowSplit, void* laneSplit, CooToCsrTilingData tiling);

}  // namespace opsgnn

#endif  // OPS_GNN_COO_TO_CSR_LAUNCH_H
