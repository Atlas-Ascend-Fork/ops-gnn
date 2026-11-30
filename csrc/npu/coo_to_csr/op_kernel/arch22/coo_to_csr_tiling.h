/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_COO_TO_CSR_TILING_H
#define OPS_GNN_COO_TO_CSR_TILING_H

#include <cstdint>

namespace opsgnn {

// Field order is shared by the count and scatter entries of arch22/coo_to_csr_kernel.h.
// It travels by value as the last kernel argument, so the layout is the contract.
struct CooToCsrTilingData {
    int64_t nnz;            // number of edges (length of row/col)
    uint32_t numRows;       // number of rows of the COO matrix (indptr length - 1)
    uint32_t ubAvailable;   // per-AIV UB budget in bytes, reserved head room removed
    uint32_t hasData;       // 1 when an explicit COO data array is present
};

// Two reduction words per AIV: the smallest and largest row id it counted.
constexpr uint32_t COO_TO_CSR_REDUCE_WORDS = 2;

// One cache line per AIV keeps two blocks from scalar-writing the same line.
constexpr uint32_t COO_TO_CSR_CACHE_LINE_BYTES = 64;

// Sentinel pair written by an AIV whose row range saw no edge. The host skips
// those reductions; 0xFFFFFFFF cannot be a valid uint32 rank of a counted row.
constexpr uint32_t COO_TO_CSR_REDUCE_EMPTY = 0xFFFFFFFFu;

// Pipe bookkeeping and the alignment tail stay outside the UB budget handed to
// the kernels, so the buffers they allocate cannot overrun the physical UB.
constexpr uint32_t COO_TO_CSR_UB_RESERVED_BYTES = 8 * 1024;

// Smallest DMA chunk worth issuing; the band sizing leaves room for two of them
// on top of the row-sized working set.
constexpr uint32_t COO_TO_CSR_MIN_CHUNK_ELEMS = 16;

}  // namespace opsgnn

#endif  // OPS_GNN_COO_TO_CSR_TILING_H
