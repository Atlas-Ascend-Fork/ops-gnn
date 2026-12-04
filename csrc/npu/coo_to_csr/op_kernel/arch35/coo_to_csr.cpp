/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of COO -> CSR: a SIMT counting sort.
//
//   count   -- every block owns one disjoint row range of the band, keeps that
//              range's histogram in UB and filters the edge array once, then
//              publishes the histogram slice. The ranges tile the band, so no
//              global atomic is used and the host does not clear `counts`;
//   scatter -- every block owns one disjoint row range and splits the edge array
//              into one contiguous slice per lane. A lane counts its own slice
//              into its private cursor vector, the lanes then trade those counts
//              for their per-row start offset (lane 0 first, so the global edge
//              order is preserved), and each lane replays its slice
//              sequentially into the final CSR slots.
//
// The lane cursors are the only cross-lane state, so a row written by several
// lanes still receives its edges in input order and the result does not depend
// on the scheduling of the lanes. That is the same stable contract as arch22.

#include "coo_to_csr/op_kernel/common/coo_to_csr_launch.h"
#include "coo_to_csr/op_kernel/common/coo_to_csr_tiling.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/coo_to_csr.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// The histogram is embarrassingly parallel, so it uses a full SIMT block. The
// scatter needs one contiguous slice per lane to stay stable; 32 lanes still
// leave every block with enough independent work while keeping the lane cursor
// workspace small.
constexpr uint32_t kCountThreads = 256;
constexpr uint32_t kScatterLanes = opsgnn::COO_TO_CSR_SCATTER_LANES;

// The reduction only exists for the arch22 row-ownership check; the arch35
// count is range tiled, so every block publishes the "empty range" pair.
__simt_callee__ __aicore__ inline void PublishEmptyReduction(__gm__ uint32_t* reduces, uint32_t block)
{
    reduces[block * opsgnn::COO_TO_CSR_REDUCE_WORDS] = opsgnn::COO_TO_CSR_REDUCE_EMPTY;
    reduces[block * opsgnn::COO_TO_CSR_REDUCE_WORDS + 1] = opsgnn::COO_TO_CSR_REDUCE_EMPTY;
}

// Pass 1: per-row histogram of the band. Out-of-range ids are skipped; the host
// total check turns a short sum into the expected argument error.
template <typename IdT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCountThreads) void CountSimt(
    __gm__ const IdT* rows, __ubuf__ uint32_t* hist, __gm__ uint32_t* counts,
    __gm__ uint32_t* reduces, __gm__ const uint32_t* rowSplit, int64_t nnz)
{
    const uint32_t block = Simt::GetBlockIdx();
    const uint32_t rowBegin = rowSplit[block];
    const uint32_t rowEnd = rowSplit[block + 1];
    if (rowBegin >= rowEnd) {
        // Empty range: the padded split makes this uniform across the block.
        if (Simt::GetThreadIdx() == 0) {
            PublishEmptyReduction(reduces, block);
        }
        return;
    }

    const uint32_t thread = Simt::GetThreadIdx();
    const uint32_t threads = Simt::GetThreadNum();
    const uint32_t localRows = rowEnd - rowBegin;
    for (uint32_t i = thread; i < localRows; i += threads) {
        hist[i] = 0;
    }
    asc_syncthreads();

    // Every block filters the whole edge array against its own row range, so the
    // scan strides by the block's own thread count, not by the grid.
    for (int64_t edge = thread; edge < nnz; edge += threads) {
        const int64_t row = static_cast<int64_t>(rows[edge]);
        if (row < static_cast<int64_t>(rowBegin) || row >= static_cast<int64_t>(rowEnd)) {
            continue;
        }
        asc_atomic_add(&hist[static_cast<uint32_t>(row) - rowBegin], 1u);
    }
    asc_syncthreads();

    for (uint32_t i = thread; i < localRows; i += threads) {
        counts[rowBegin + i] = hist[i];
    }
    if (Simt::GetThreadIdx() == 0) {
        PublishEmptyReduction(reduces, block);
    }
}

// Band-local slot of `edge`, or -1 when the edge belongs to another block's row
// range. Both scatter passes share this filter so the two loops stay in sync.
template <typename IdT>
__simt_callee__ __aicore__ inline int32_t EdgeSlot(__gm__ const IdT* rows, int64_t edge, uint32_t rowBegin,
                                                   uint32_t rowEnd, uint32_t bandOffset)
{
    const int64_t row = static_cast<int64_t>(rows[edge]);
    if (row < static_cast<int64_t>(rowBegin) || row >= static_cast<int64_t>(rowEnd)) {
        return -1;
    }
    return static_cast<int32_t>(bandOffset + static_cast<uint32_t>(row) - rowBegin);
}

// Adds one lane's slice of the edge array to its private row cursors.
template <typename IdT>
__simt_callee__ __aicore__ inline void CountLaneSlice(
    __gm__ const IdT* rows, __gm__ IdT* cursor, int64_t begin, int64_t end,
    uint32_t rowBegin, uint32_t rowEnd, uint32_t bandOffset)
{
    for (int64_t edge = begin; edge < end; ++edge) {
        const int32_t slot = EdgeSlot(rows, edge, rowBegin, rowEnd, bandOffset);
        if (slot >= 0) {
            cursor[slot] += 1;
        }
    }
}

// Turns the per-lane counts of one row into per-lane start slots. A lane walks
// the lanes in order, so lane t starts after every edge of lanes 0..t-1.
template <typename IdT>
__simt_callee__ __aicore__ inline void PrefixLaneSlots(
    __gm__ IdT* laneSplit, __gm__ const IdT* indptr, uint32_t rowBegin, uint32_t localRows,
    uint32_t bandOffset, uint32_t bandRows, uint32_t lane, uint32_t lanes)
{
    for (uint32_t i = lane; i < localRows; i += lanes) {
        IdT running = indptr[rowBegin + i];
        for (uint32_t l = 0; l < lanes; ++l) {
            __gm__ IdT* slot = laneSplit + static_cast<int64_t>(l) * bandRows + bandOffset + i;
            const IdT count = *slot;
            *slot = running;
            running += count;
        }
    }
}

// Replays one lane's slice in edge order and places each edge at its cursor.
template <typename IdT>
__simt_callee__ __aicore__ inline void WriteLaneSlice(
    __gm__ const IdT* rows, __gm__ const IdT* cols, __gm__ const IdT* data,
    __gm__ IdT* outIndices, __gm__ IdT* outData, __gm__ IdT* cursor,
    int64_t begin, int64_t end, uint32_t rowBegin, uint32_t rowEnd,
    uint32_t bandOffset, uint32_t hasData)
{
    for (int64_t edge = begin; edge < end; ++edge) {
        const int32_t slot = EdgeSlot(rows, edge, rowBegin, rowEnd, bandOffset);
        if (slot < 0) {
            continue;
        }
        const IdT position = cursor[slot];
        cursor[slot] = position + 1;
        outIndices[position] = cols[edge];
        outData[position] = hasData != 0 ? data[edge] : static_cast<IdT>(edge);
    }
}

// Pass 2: stable scatter. `laneSplit` is one lane workspace shared by every band
// of the conversion; the vector is reused as the lane's edge count and then as the
// lane's starting slot of every row. Reuse is safe because the bands run in order
// on one stream and each band clears its own cursor rows before counting.
template <typename IdT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kScatterLanes) void ScatterSimt(
    __gm__ const IdT* rows, __gm__ const IdT* cols, __gm__ const IdT* data,
    __gm__ const IdT* indptr, __gm__ IdT* outIndices, __gm__ IdT* outData,
    __gm__ const uint32_t* rowSplit, __gm__ IdT* laneSplit,
    int64_t nnz, uint32_t hasData, uint32_t bandRows)
{
    const uint32_t lane = Simt::GetThreadIdx();
    const uint32_t lanes = Simt::GetThreadNum();
    const uint32_t block = Simt::GetBlockIdx();

    const uint32_t rowBegin = rowSplit[block];
    const uint32_t rowEnd = rowSplit[block + 1];
    if (rowBegin >= rowEnd) {
        // Whole-block idle range: the split is padded, so the return is uniform
        // across the threads of this block and no barrier is crossed.
        return;
    }
    const uint32_t bandOffset = rowBegin - rowSplit[0];
    const uint32_t localRows = rowEnd - rowBegin;
    __gm__ IdT* cursor = laneSplit + static_cast<int64_t>(lane) * bandRows;

    // Private count vectors start at zero for the block's row range.
    for (uint32_t i = 0; i < localRows; ++i) {
        cursor[bandOffset + i] = 0;
    }
    asc_syncthreads();

    // Lane t owns the t-th contiguous slice of the edge array, so one global
    // pass over the edges is enough to count every row of the block.
    const int64_t slice = (nnz + static_cast<int64_t>(lanes) - 1) / static_cast<int64_t>(lanes);
    const int64_t begin = static_cast<int64_t>(lane) * slice;
    const int64_t end = begin + slice < nnz ? begin + slice : nnz;
    CountLaneSlice(rows, cursor, begin, end, rowBegin, rowEnd, bandOffset);
    asc_syncthreads();

    PrefixLaneSlots(laneSplit, indptr, rowBegin, localRows, bandOffset, bandRows, lane, lanes);
    asc_syncthreads();

    WriteLaneSlice(rows, cols, data, outIndices, outData, cursor, begin, end,
                   rowBegin, rowEnd, bandOffset, hasData);
}

template <typename IdT>
__attribute__((aiv)) __global__ __aicore__ void CooToCsrCountKernel(
    __gm__ const IdT* rows, __gm__ uint32_t* counts, __gm__ uint32_t* reduces,
    __gm__ const uint32_t* rowSplit, opsgnn::CooToCsrTilingData tiling)
{
    // One uint32 histogram entry for every row this block owns. The host hands
    // the per-block row count over in the tiling, so the allocation never
    // depends on the launch geometry.
    TPipe pipe;
    TBuf<TPosition::VECCALC> histBuf;
    pipe.InitBuffer(histBuf, static_cast<int32_t>(tiling.rowsPerBlock * sizeof(uint32_t)));
    LocalTensor<uint32_t> hist = histBuf.Get<uint32_t>();
    __ubuf__ uint32_t* histPtr = reinterpret_cast<__ubuf__ uint32_t*>(hist.GetPhyAddr());
    Simt::VF_CALL<CountSimt<IdT>>(Simt::Dim3{kCountThreads}, rows, histPtr, counts, reduces,
                                  rowSplit, tiling.nnz);
}

template <typename IdT>
__attribute__((aiv)) __global__ __aicore__ void CooToCsrScatterKernel(
    __gm__ const IdT* rows, __gm__ const IdT* cols, __gm__ const IdT* data,
    __gm__ const IdT* indptr, __gm__ IdT* outIndices, __gm__ IdT* outData,
    __gm__ const uint32_t* rowSplit, __gm__ IdT* laneSplit,
    int64_t nnz, uint32_t hasData, uint32_t bandRows)
{
    Simt::VF_CALL<ScatterSimt<IdT>>(Simt::Dim3{kScatterLanes}, rows, cols, data, indptr,
                                    outIndices, outData, rowSplit, laneSplit, nnz, hasData, bandRows);
}

}  // namespace

namespace opsgnn {

template <typename IdT>
void CooToCsrCount(uint32_t blocks, aclrtStream stream, const IdT* row, uint32_t* counts,
                   uint32_t* reduces, uint32_t* rowSplit, CooToCsrTilingData tiling)
{
    CooToCsrCountKernel<IdT><<<blocks, nullptr, stream>>>(row, counts, reduces, rowSplit, tiling);
}

template <typename IdT>
void CooToCsrScatter(uint32_t blocks, aclrtStream stream, const IdT* row, const IdT* col,
                     const IdT* data, const IdT* indptr, IdT* outIndices, IdT* outData,
                     uint32_t* rowSplit, void* laneSplit, CooToCsrTilingData tiling)
{
    IdT* cursor = reinterpret_cast<IdT*>(laneSplit);
    CooToCsrScatterKernel<IdT><<<blocks, nullptr, stream>>>(row, col, data, indptr, outIndices,
                                                            outData, rowSplit, cursor,
                                                            tiling.nnz, tiling.hasData,
                                                            tiling.bandRows);
}

}  // namespace opsgnn

// The explicit instantiation list is shared with arch22; see the header.
#include "coo_to_csr/op_kernel/common/coo_to_csr_instantiate.h"

