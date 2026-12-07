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
#include <cstdint>

// Tiling block and band table for the two CSRMM passes (count / fill).
struct CsrMmTilingData {
    uint32_t numRows;       // A rows (output rows)
    uint32_t numInner;      // A cols / B rows
    uint32_t numCols;       // B cols (output cols)
    uint32_t nnzA;          // number of A non-zeros
    uint32_t nnzB;          // number of B non-zeros
    uint32_t numBands;      // number of (row x B segment) entries
    uint32_t numGroups;     // number of row groups (each block unit)
    uint32_t ubAvailable;   // per-core UB budget in bytes (runtime query)
    uint32_t bandRowsCap;   // max rows per group (count/c_indptr staging)
    uint32_t wspanCap;      // max B column window span (buffer sizing)
    uint32_t bLenCap;       // max B slice length (buffer sizing)
    uint32_t aChunkElems;   // A row chunk size in elements
    uint32_t isFp16;        // 1 = FP16 value dtype (fill pass)
    uint32_t outId64;       // 1 = output indices are int64
};

// One row-major work item: a segment of a single output row's A entries whose
// referenced B rows [wmin, wmax] form one contiguous B slice. A row may be
// split into consecutive segments that each fit the UB budget; the segments of
// a row are processed back-to-back by one block (the per-row marker state spans
// them) and the last segment carries isLastSeg = 1.
struct CsrMmBandEntry {
    uint32_t row;       // global output row
    uint32_t wmin;      // A-index (B row) range of this segment
    uint32_t wmax;
    uint32_t bStart;    // B slice start = B_indptr[wmin]
    uint32_t bLen;      // B slice length = B_indptr[wmax + 1] - B_indptr[wmin]
    uint32_t aStart;    // A element slice start (within the row's run)
    uint32_t aLen;      // A element slice length
    uint32_t isLastSeg; // 1 = last segment of the row
};

// Design caps. The host may shrink them to fit ubAvailable; the kernels size
// their UB buffers from the tiling-provided caps.
constexpr uint32_t CSRMM_MAX_ROWS_PER_BAND = 4096;  // indptr window <= 16KB
constexpr uint32_t CSRMM_MAX_WSPAN = 4096;          // B window span cap
constexpr uint32_t CSRMM_MAX_BLEN = 12288;          // FP32 B slice cap
constexpr uint32_t CSRMM_MAX_BLEN_FP16 = 6144;      // FP16 (cast buffer) cap
constexpr uint32_t CSRMM_A_CHUNK_ELEMS = 2048;      // A row chunk cap
