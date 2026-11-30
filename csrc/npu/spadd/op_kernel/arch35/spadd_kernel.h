/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Ascend 950 (arch35) implementation of spadd.
//
// dav-3510 runs SIMT code, so the operator keeps the same five stages as the
// arch22 build without its 32-byte block tiling:
//
//   1. narrow the int64 COO indices to int32 and validate them,
//   2. build the CSR row pointers of both operands (the row ids are sorted, so a
//      binary search per row replaces a histogram and a scan) and reject a column
//      that is not strictly ascending inside its row,
//   3. count the unique coordinates of every output row with an ordered two-way
//      merge of the two operand rows,
//   4. prefix sum those counts into the output row pointers,
//   5. merge both operands again and write the coalesced COO result.
//
// Every parallel pass is a global thread-stride loop: the number of blocks is
// chosen by the launcher, and the threads of all blocks share one stride.
#pragma once
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"

// The scalar helpers shared with arch22 need the SIMT callee annotation here.
#define SPADD_SIMT_DEVICE 1
#include "../common/spadd_common.h"
#include "../common/spadd_device.h"
#include "spadd_tiling.h"

namespace {

// Global thread id and stride across every launched block. The parallel passes
// are plain global thread-stride loops, so no per-block bookkeeping is needed.
__simt_callee__ __aicore__ inline int64_t GlobalThreadId()
{
    return static_cast<int64_t>(AscendC::Simt::GetBlockIdx()) * AscendC::Simt::GetThreadNum() +
           AscendC::Simt::GetThreadIdx();
}

__simt_callee__ __aicore__ inline int64_t GlobalThreadStride()
{
    return static_cast<int64_t>(AscendC::Simt::GetBlockNum()) * AscendC::Simt::GetThreadNum();
}

}  // namespace

// Narrow both int64 COO sides to int32, reject a coordinate outside its matrix
// and a row id that is not ascending, and replace a rejected coordinate with
// (0, 0) so the following passes stay inside their buffers.
__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void ConvertIndicesSimt(
    __gm__ const int64_t* rowA, __gm__ const int64_t* colA, __gm__ const int64_t* rowB,
    __gm__ const int64_t* colB, __gm__ int32_t* rowA32, __gm__ int32_t* colA32,
    __gm__ int32_t* rowB32, __gm__ int32_t* colB32, SpaddShape shape, __gm__ int32_t* error)
{
    const int64_t tid = GlobalThreadId();
    const int64_t stride = GlobalThreadStride();
    for (int64_t e = tid; e < shape.nnzA; e += stride) {
        int64_t row = rowA[e];
        int64_t col = colA[e];
        if (row < 0 || row >= shape.rows || col < 0 || col >= shape.cols) {
            asc_atomic_add(error, 1);
            row = 0;
            col = 0;
        }
        if (e > 0 && rowA[e] < rowA[e - 1]) {
            asc_atomic_add(error, 1);
        }
        rowA32[e] = static_cast<int32_t>(row);
        colA32[e] = static_cast<int32_t>(col);
    }
    for (int64_t e = tid; e < shape.nnzB; e += stride) {
        int64_t row = rowB[e];
        int64_t col = colB[e];
        if (row < 0 || row >= shape.rows || col < 0 || col >= shape.cols) {
            asc_atomic_add(error, 1);
            row = 0;
            col = 0;
        }
        if (e > 0 && rowB[e] < rowB[e - 1]) {
            asc_atomic_add(error, 1);
        }
        rowB32[e] = static_cast<int32_t>(row);
        colB32[e] = static_cast<int32_t>(col);
    }
}

// First edge of the sorted ``rows`` array whose row id is at least ``target``.
__simt_callee__ __aicore__ inline int32_t LowerBoundRow(__gm__ const int32_t* rows, int32_t edges,
                                                        int32_t target)
{
    int32_t low = 0;
    int32_t high = edges;
    while (low < high) {
        const int32_t mid = low + (high - low) / 2;
        if (rows[mid] < target) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// CSR row pointers of one narrowed side. One thread owns one row pointer, and the
// closing pointer belongs to thread 0 after the row loop. The column order is
// validated over the edges: inside a row the columns must strictly ascend, which
// rejects duplicate coordinates.
__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void BuildRowPtrSimt(
    __gm__ const int32_t* rows, __gm__ const int32_t* colInd, __gm__ int32_t* rowPtr,
    int32_t edges, int32_t rowsTotal, __gm__ int32_t* error)
{
    const int64_t tid = GlobalThreadId();
    const int64_t stride = GlobalThreadStride();
    for (int64_t row = tid; row < rowsTotal; row += stride) {
        rowPtr[row] = LowerBoundRow(rows, edges, static_cast<int32_t>(row));
    }
    for (int64_t e = tid + 1; e < edges; e += stride) {
        if (rows[e] == rows[e - 1] && colInd[e] <= colInd[e - 1]) {
            asc_atomic_add(error, 1);
        }
    }
    if (tid == 0) {
        rowPtr[rowsTotal] = edges;
    }
}

// Unique columns of one output row, from the union walk shared with arch22.
__simt_callee__ __aicore__ inline int32_t CountUnionRow(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const int32_t* rowPtrB,
    __gm__ const int32_t* colIndB, int32_t row)
{
    return opsgnn::SpaddUnionCount(colIndA, rowPtrA[row], rowPtrA[row + 1], colIndB, rowPtrB[row],
                                   rowPtrB[row + 1], SPADD_MAX_COL);
}

// One thread owns one output row, so the counts need neither atomics nor shared
// memory.
__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void CountRowsSimt(
    __gm__ const int32_t* rowPtrA, __gm__ const int32_t* colIndA, __gm__ const int32_t* rowPtrB,
    __gm__ const int32_t* colIndB, __gm__ int32_t* counts, int32_t numRows)
{
    const int64_t tid = GlobalThreadId();
    const int64_t stride = GlobalThreadStride();
    for (int64_t row = tid; row < numRows; row += stride) {
        counts[row] = CountUnionRow(rowPtrA, colIndA, rowPtrB, colIndB,
                                    static_cast<int32_t>(row));
    }
}

// Prefix sum in three passes: the exclusive scan of one chunk, the scan of the
// chunk totals, then the chunk offsets. The chunk totals are spread over one
// padded slot each so both architectures can share the Host allocation.
__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void ScanLocalSimt(
    __gm__ const int32_t* counts, __gm__ int32_t* offsets, __gm__ int32_t* chunkSums,
    int32_t count, int32_t chunkSize, int32_t numChunks)
{
    const int64_t tid = GlobalThreadId();
    const int64_t stride = GlobalThreadStride();
    for (int64_t chunk = tid; chunk < numChunks; chunk += stride) {
        const int64_t begin = chunk * chunkSize;
        const int64_t end = begin + chunkSize < count ? begin + chunkSize : count;
        int32_t running = 0;
        for (int64_t i = begin; i < end; ++i) {
            offsets[i] = running;
            running += counts[i];
        }
        chunkSums[chunk * SPADD_CHUNK_SUM_STRIDE_INT32] = running;
    }
}

__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void ScanChunksSimt(
    __gm__ const int32_t* chunkSums, __gm__ int32_t* chunkPrefix, __gm__ int32_t* offsets,
    int32_t count, int32_t numChunks)
{
    if (GlobalThreadId() != 0) {
        return;
    }
    int32_t running = 0;
    for (int32_t chunk = 0; chunk < numChunks; ++chunk) {
        chunkPrefix[chunk] = running;
        running += chunkSums[chunk * SPADD_CHUNK_SUM_STRIDE_INT32];
    }
    // The last chunk total is the length of the whole scan, so the closing
    // boundary is known here and needs no further kernel.
    offsets[count] = running;
}

__simt_vf__ __aicore__ __launch_bounds__(SPADD_THREADS) void ScanAddSimt(
    __gm__ int32_t* offsets, __gm__ const int32_t* chunkPrefix, int32_t count, int32_t chunkSize,
    int32_t numChunks)
{
    const int64_t tid = GlobalThreadId();
    const int64_t stride = GlobalThreadStride();
    for (int64_t chunk = tid; chunk < numChunks; chunk += stride) {
        const int32_t base = chunkPrefix[chunk];
        const int64_t begin = chunk * chunkSize;
        const int64_t end = begin + chunkSize < count ? begin + chunkSize : count;
        for (int64_t i = begin; i < end; ++i) {
            offsets[i] += base;
        }
    }
}

#include "spadd_merge.h"
