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

// Field order is shared by the count and scatter entries of both the arch22 and
// the arch35 kernel. It travels by value as the last kernel argument, so the
// layout is the contract.
struct CooToCsrTilingData {
    int64_t nnz;            // number of edges (length of row/col)
    uint32_t numRows;       // number of rows of the COO matrix (indptr length - 1)
    uint32_t ubAvailable;   // per-AIV UB budget in bytes, reserved head room removed
    uint32_t hasData;       // 1 when an explicit COO data array is present
    uint32_t bandRows;      // rows of the current band, the arch35 scatter lane stride
    uint32_t rowsPerBlock;  // ceil(bandRows / blocks), the arch35 count histogram size
};

// Two reduction words per AIV: the smallest and largest row id it counted.
constexpr uint32_t COO_TO_CSR_REDUCE_WORDS = 2;

// One cache line per AIV keeps two blocks from scalar-writing the same line.
constexpr uint32_t COO_TO_CSR_CACHE_LINE_BYTES = 64;

// Sentinel pair written by an AIV whose row range saw no edge. The host skips
// those reductions; 0xFFFFFFFF cannot be a valid uint32 rank of a counted row.
constexpr uint32_t COO_TO_CSR_REDUCE_EMPTY = 0xFFFFFFFFu;

// Pipe bookkeeping and the alignment tail stay outside the UB budget handed to
// the arch22 kernels, so the buffers they allocate cannot overrun the physical UB.
constexpr uint32_t COO_TO_CSR_UB_RESERVED_BYTES = 8 * 1024;

// Smallest DMA chunk worth issuing; the arch22 band sizing leaves room for two
// of them on top of the row-sized working set.
constexpr uint32_t COO_TO_CSR_MIN_CHUNK_ELEMS = 16;

// arch35 SIMT lane count of the scatter block. Every lane owns one contiguous
// slice of the edge array and keeps a private row cursor, so the lanes together
// reproduce the global edge order without cross-lane atomics.
constexpr uint32_t COO_TO_CSR_SCATTER_LANES = 32;

// arch35 count rows per block. The histogram lives in the UB window the SIMT
// vector function can address, which is far smaller than the whole UB (the
// per-thread stacks take the rest), so a count block owns at most this many rows
// and the host bands the rows accordingly.
constexpr uint32_t COO_TO_CSR_SIMT_COUNT_ROWS = 2048;

// arch35 lane workspace budget in bytes. The scatter keeps one cursor vector of
// rowsPerBand entries per lane, so one shared slab costs
// lanes * rowsPerBand * sizeof(IdT) of GM and is reused by every band of the
// conversion (bands run in order on one stream). The host sizes the band to this
// budget; wider graphs are split into bands instead of growing the workspace.
constexpr int64_t COO_TO_CSR_SIMT_LANE_BYTES = 128 * 1024 * 1024;

}  // namespace opsgnn

#endif  // OPS_GNN_COO_TO_CSR_TILING_H
