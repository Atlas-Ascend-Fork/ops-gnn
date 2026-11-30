/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_GNN_COO_TO_CSR_KERNEL_H
#define OPS_GNN_COO_TO_CSR_KERNEL_H

#include <acl/acl.h>
#include <cstdint>

#include "kernel_operator.h"

#include "coo_to_csr/op_kernel/arch22/coo_to_csr_tiling.h"

/**
 * COO -> CSR by counting sort, two passes on one stream with a host-side
 * exclusive scan between them:
 *
 *   count   -- every AIV owns a disjoint row range [rowSplit[b], rowSplit[b+1]),
 *              streams row[] through UB in chunks and builds a histogram of the
 *              rows that fall in its range, then publishes it as a slice of
 *              `counts` and its observed [min, max] as a reduction pair;
 *   host    -- exclusive scan of the per-row counts into `indptr`;
 *   scatter -- the same row partition replays row/col/data in global edge
 *              order and writes each edge at `indptr[row] + cursor[row]++`,
 *              which keeps the relative order of the edges of one row.
 *
 * The row ranges tile [0, numRows) without overlap, so no cross-core atomic is
 * needed and the result is independent of the number of AIVs. When numRows is
 * too large for one row-sized working set to fit UB, the host launches both
 * passes once per row band (see op_host/coo_to_csr.cpp).
 *
 * All bulk GM traffic is DataCopyPad (never a scalar store into GM); control
 * tables (`rowSplit`, `tiling`) are read through typed `__gm__` pointers.
 */

namespace opsgnn {
namespace coo_to_csr_detail {

using namespace AscendC;

// Explicit hard-event pair for the scalar <-> MTE boundaries. The compiler's
// auto-sync pass covers most of them, but the dependencies must be visible in
// the source: the histogram copy is one it misses, and the cursor/staging
// buffers follow the same TBuf pattern as coo_has_duplicate, where the repo
// spells the events out.
template <HardEvent Event>
__aicore__ inline void Sync()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// ---------------------------------------------------------------------------
// Pass 1: per-AIV row histogram + min/max reduction.
// ---------------------------------------------------------------------------
template <typename IdT>
class CooToCsrCountKernel {
 public:
    __aicore__ inline void Init(__gm__ const IdT* rows, __gm__ uint32_t* counts, __gm__ uint32_t* reduces,
                                __gm__ const uint32_t* rowSplit, const CooToCsrTilingData& tiling, TPipe* pipe)
    {
        nnz = tiling.nnz;
        numRows = tiling.numRows;
        const uint32_t ubAvailable = tiling.ubAvailable;

        rowsGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(rows), nnz);
        countsGm.SetGlobalBuffer(counts, numRows);
        reducesGm.SetGlobalBuffer(reduces, GetBlockNum() * COO_TO_CSR_REDUCE_WORDS);

        const uint32_t blockIdx = GetBlockIdx();
        rowBegin = rowSplit[blockIdx];
        rowEnd = rowSplit[blockIdx + 1];
        if (rowBegin >= rowEnd) {
            // Idle AIV: it only publishes the "no edge in range" sentinel, so a
            // single 64-byte staging line is all the UB it needs.
            pipe->InitBuffer(reduceBuf, COO_TO_CSR_CACHE_LINE_BYTES);
            initialized = false;
            return;
        }

        // UB budget: a double-buffered stream chunk plus the histogram. The host
        // banding guarantees the histogram fits and leaves room for the chunk.
        const uint32_t histBytes = (rowEnd - rowBegin) * sizeof(uint32_t);
        uint32_t chunkBytes = (ubAvailable - histBytes) / 2;
        chunkBytes &= ~static_cast<uint32_t>(sizeof(IdT) - 1);
        chunkElems = chunkBytes / sizeof(IdT);
        if (chunkElems == 0) {
            chunkElems = 1;
        }

        pipe->InitBuffer(streamQ, 2, chunkElems * sizeof(IdT));
        pipe->InitBuffer(histBuf, histBytes);
        pipe->InitBuffer(reduceBuf, COO_TO_CSR_CACHE_LINE_BYTES);
        hist = histBuf.Get<uint32_t>();
        for (uint32_t r = 0; r < rowEnd - rowBegin; ++r) {
            hist.SetValue(r, 0);
        }
        minRow = rowEnd;
        maxRow = rowBegin;
        initialized = true;
    }

    __aicore__ inline void Process()
    {
        if (rowBegin >= rowEnd) {
            // Empty range: min > max marks it as "no edge counted".
            WriteReduce(COO_TO_CSR_REDUCE_EMPTY, COO_TO_CSR_REDUCE_EMPTY);
            return;
        }
        const IdT begin = static_cast<IdT>(rowBegin);
        const IdT end = static_cast<IdT>(rowEnd);
        DataCopyPadExtParams<IdT> pad{false, 0, 0, 0};
        for (int64_t base = 0; base < nnz; base += chunkElems) {
            const uint32_t count = static_cast<uint32_t>(nnz - base < chunkElems ? nnz - base : chunkElems);
            LocalTensor<IdT> buf = streamQ.AllocTensor<IdT>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(IdT)), 0, 0, 0};
            DataCopyPad(buf, rowsGm[base], copyParams, pad);
            streamQ.EnQue(buf);
            buf = streamQ.DeQue<IdT>();
            for (uint32_t i = 0; i < count; ++i) {
                const IdT row = buf.GetValue(i);
                if (row >= begin && row < end) {
                    const uint32_t slot = static_cast<uint32_t>(row - begin);
                    hist.SetValue(slot, hist.GetValue(slot) + 1);
                    if (row < minRow) {
                        minRow = row;
                    }
                    if (row > maxRow) {
                        maxRow = row;
                    }
                }
            }
            streamQ.FreeTensor(buf);
        }

        // Publish the histogram into this AIV's private slice of `counts`.
        // The histogram is filled by scalar writes inside the streaming loop,
        // so the outbound DMA must wait until they are visible to MTE3.
        Sync<HardEvent::S_MTE3>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>((rowEnd - rowBegin) * sizeof(uint32_t)), 0, 0, 0};
        DataCopyPad(countsGm[rowBegin], hist, copyParams);
        const bool sawEdge = minRow <= maxRow;
        WriteReduce(sawEdge ? static_cast<uint32_t>(minRow) : COO_TO_CSR_REDUCE_EMPTY,
                    sawEdge ? static_cast<uint32_t>(maxRow) : COO_TO_CSR_REDUCE_EMPTY);
    }

 private:
    // The [min, max] pair leaves through a small staging buffer: every AIV owns a
    // cache-line-aligned slab, so no two blocks touch the same line.
    __aicore__ inline void WriteReduce(uint32_t low, uint32_t high)
    {
        LocalTensor<uint32_t> reduce = reduceBuf.Get<uint32_t>();
        reduce.SetValue(0, low);
        reduce.SetValue(1, high);
        Sync<HardEvent::S_MTE3>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(COO_TO_CSR_REDUCE_WORDS * sizeof(uint32_t)), 0, 0, 0};
        DataCopyPad(reducesGm[GetBlockIdx() * COO_TO_CSR_REDUCE_WORDS], reduce, copyParams);
    }

    GlobalTensor<IdT> rowsGm;
    GlobalTensor<uint32_t> countsGm;
    GlobalTensor<uint32_t> reducesGm;
    TQue<TPosition::VECIN, 2> streamQ;
    TBuf<TPosition::VECCALC> histBuf;
    TBuf<TPosition::VECCALC> reduceBuf;
    LocalTensor<uint32_t> hist;
    int64_t nnz = 0;
    uint32_t numRows = 0;
    uint32_t rowBegin = 0;
    uint32_t rowEnd = 0;
    uint32_t chunkElems = 0;
    IdT minRow = 0;
    IdT maxRow = 0;
    bool initialized = false;
};

// ---------------------------------------------------------------------------
// Pass 2: stable scatter of col/data into CSR order.
// ---------------------------------------------------------------------------
template <typename IdT>
class CooToCsrScatterKernel {
 public:
    __aicore__ inline void Init(__gm__ const IdT* rows, __gm__ const IdT* cols, __gm__ const IdT* data,
                                __gm__ const IdT* indptr, __gm__ IdT* outIndices, __gm__ IdT* outData,
                                __gm__ const uint32_t* rowSplit, const CooToCsrTilingData& tiling, TPipe* pipe)
    {
        nnz = tiling.nnz;
        numRows = tiling.numRows;
        hasData = tiling.hasData;
        const uint32_t ubAvailable = tiling.ubAvailable;

        rowsGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(rows), nnz);
        colsGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(cols), nnz);
        if (hasData != 0) {
            dataGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(data), nnz);
        }
        indptrGm.SetGlobalBuffer(const_cast<__gm__ IdT*>(indptr), numRows + 1);
        outIndicesGm.SetGlobalBuffer(outIndices, nnz);
        outDataGm.SetGlobalBuffer(outData, nnz);

        const uint32_t blockIdx = GetBlockIdx();
        rowBegin = rowSplit[blockIdx];
        rowEnd = rowSplit[blockIdx + 1];
        if (rowBegin >= rowEnd) {
            return;
        }

        // UB budget: the row cursor, two output staging buffers and three
        // double-buffered stream chunks (row, col, data). The host banding keeps
        // the cursor at half of the budget, so the rest always fits.
        const uint32_t range = rowEnd - rowBegin;
        const uint32_t cursorBytes = range * sizeof(IdT);
        if (cursorBytes + sizeof(IdT) > ubAvailable) {
            return;
        }
        uint32_t rest = ubAvailable - cursorBytes;
        const uint32_t stageBytes = rest / 4 & ~static_cast<uint32_t>(3);
        rest -= stageBytes * 2;
        uint32_t chunkBytes = rest / 6 & ~static_cast<uint32_t>(sizeof(IdT) - 1);
        chunkElems = chunkBytes / sizeof(IdT);
        if (chunkElems == 0) {
            chunkElems = 1;
        }
        stageElems = stageBytes / sizeof(IdT);
        if (stageElems == 0) {
            stageElems = 1;
        }

        pipe->InitBuffer(rowsQ, 2, chunkElems * sizeof(IdT));
        pipe->InitBuffer(colsQ, 2, chunkElems * sizeof(IdT));
        if (hasData != 0) {
            pipe->InitBuffer(dataQ, 2, chunkElems * sizeof(IdT));
        }
        pipe->InitBuffer(cursorBuf, cursorBytes);
        pipe->InitBuffer(stageColBuf, stageBytes);
        pipe->InitBuffer(stageEidBuf, stageBytes);

        // Cursors start at each row's indptr base: stream the AIV's slice in.
        LocalTensor<IdT> cursor = cursorBuf.Get<IdT>();
        DataCopyPadExtParams<IdT> pad{false, 0, 0, 0};
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(range * sizeof(IdT)), 0, 0, 0};
        DataCopyPad(cursor, indptrGm[rowBegin], copyParams, pad);
        initialized = true;
    }

    __aicore__ inline void Process()
    {
        if (!initialized) {
            return;
        }
        beginRow = static_cast<IdT>(rowBegin);
        endRow = static_cast<IdT>(rowEnd);
        cur = cursorBuf.Get<IdT>();
        stageCol = stageColBuf.Get<IdT>();
        stageEid = stageEidBuf.Get<IdT>();
        staged = 0;
        // The cursor was streamed in by Init; PlaceEdge reads it with scalar
        // GetValue, so wait for that DMA before entering the chunk loop.
        Sync<HardEvent::MTE2_S>();
        for (int64_t base = 0; base < nnz; base += chunkElems) {
            const uint32_t count =
                static_cast<uint32_t>(nnz - base < chunkElems ? nnz - base : chunkElems);
            ProcessChunk(base, count);
        }
        FlushRun();
    }

 private:
    // Stream one edge chunk through UB and place every edge of this AIV's rows.
    __aicore__ inline void ProcessChunk(int64_t base, uint32_t count)
    {
        // One full queue cycle per array per chunk (queue discipline).
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(IdT)), 0, 0, 0};
        DataCopyPadExtParams<IdT> pad{false, 0, 0, 0};

        LocalTensor<IdT> rowBuf = rowsQ.AllocTensor<IdT>();
        DataCopyPad(rowBuf, rowsGm[base], copyParams, pad);
        rowsQ.EnQue(rowBuf);
        rowBuf = rowsQ.DeQue<IdT>();

        LocalTensor<IdT> colBuf = colsQ.AllocTensor<IdT>();
        DataCopyPad(colBuf, colsGm[base], copyParams, pad);
        colsQ.EnQue(colBuf);
        colBuf = colsQ.DeQue<IdT>();

        LocalTensor<IdT> dataBuf;
        if (hasData != 0) {
            dataBuf = dataQ.AllocTensor<IdT>();
            DataCopyPad(dataBuf, dataGm[base], copyParams, pad);
            dataQ.EnQue(dataBuf);
            dataBuf = dataQ.DeQue<IdT>();
        }

        for (uint32_t i = 0; i < count; ++i) {
            const IdT row = rowBuf.GetValue(i);
            if (row < beginRow || row >= endRow) {
                continue;
            }
            const IdT value = hasData != 0 ? dataBuf.GetValue(i) : static_cast<IdT>(base + i);
            PlaceEdge(row, colBuf.GetValue(i), value);
        }

        rowsQ.FreeTensor(rowBuf);
        colsQ.FreeTensor(colBuf);
        if (hasData != 0) {
            dataQ.FreeTensor(dataBuf);
        }
    }

    // Append one edge at the cursor of its row and stage the output run.
    __aicore__ inline void PlaceEdge(IdT row, IdT col, IdT value)
    {
        const uint32_t slot = static_cast<uint32_t>(row - beginRow);
        const IdT position = cur.GetValue(slot);
        cur.SetValue(slot, position + 1);
        if (staged == 0) {
            runBase = position;  // first slot of the current contiguous run
        } else if (position != runBase + static_cast<IdT>(staged)) {
            FlushRun();  // a gap closes the previous run
            runBase = position;
        }
        stageCol.SetValue(staged, col);
        stageEid.SetValue(staged, value);
        ++staged;
        if (staged == stageElems) {
            FlushRun();
        }
    }

    __aicore__ inline void FlushRun()
    {
        if (staged == 0) {
            return;
        }
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(staged * sizeof(IdT)), 0, 0, 0};
        // stageCol/stageEid were filled by scalar writes; make them visible to
        // MTE3, then wait for the DMA so the next run may reuse the buffers.
        Sync<HardEvent::S_MTE3>();
        DataCopyPad(outIndicesGm[runBase], stageCol, copyParams);
        DataCopyPad(outDataGm[runBase], stageEid, copyParams);
        Sync<HardEvent::MTE3_S>();
        staged = 0;
    }

    GlobalTensor<IdT> rowsGm;
    GlobalTensor<IdT> colsGm;
    GlobalTensor<IdT> dataGm;
    GlobalTensor<IdT> indptrGm;
    GlobalTensor<IdT> outIndicesGm;
    GlobalTensor<IdT> outDataGm;
    TQue<TPosition::VECIN, 2> rowsQ;
    TQue<TPosition::VECIN, 2> colsQ;
    TQue<TPosition::VECIN, 2> dataQ;
    TBuf<TPosition::VECCALC> cursorBuf;
    TBuf<TPosition::VECCALC> stageColBuf;
    TBuf<TPosition::VECCALC> stageEidBuf;
    LocalTensor<IdT> cur;
    LocalTensor<IdT> stageCol;
    LocalTensor<IdT> stageEid;
    int64_t nnz = 0;
    uint32_t numRows = 0;
    uint32_t hasData = 0;
    uint32_t staged = 0;
    uint32_t rowBegin = 0;
    uint32_t rowEnd = 0;
    uint32_t chunkElems = 0;
    uint32_t stageElems = 0;
    IdT beginRow = 0;
    IdT endRow = 0;
    IdT runBase = 0;
    bool initialized = false;
};

}  // namespace coo_to_csr_detail

}  // namespace opsgnn

// ---------------------------------------------------------------------------
// Kernel entries: one pair per supported index width.
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void coo_to_csr_count_int32(
    __gm__ int32_t* rows, __gm__ uint32_t* counts, __gm__ uint32_t* reduces, __gm__ uint32_t* rowSplit,
    opsgnn::CooToCsrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    opsgnn::coo_to_csr_detail::CooToCsrCountKernel<int32_t> op;
    op.Init(rows, counts, reduces, rowSplit, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void coo_to_csr_count_int64(
    __gm__ int64_t* rows, __gm__ uint32_t* counts, __gm__ uint32_t* reduces, __gm__ uint32_t* rowSplit,
    opsgnn::CooToCsrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    opsgnn::coo_to_csr_detail::CooToCsrCountKernel<int64_t> op;
    op.Init(rows, counts, reduces, rowSplit, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void coo_to_csr_scatter_int32(
    __gm__ int32_t* rows, __gm__ int32_t* cols, __gm__ int32_t* data, __gm__ int32_t* indptr,
    __gm__ int32_t* outIndices, __gm__ int32_t* outData, __gm__ uint32_t* rowSplit,
    opsgnn::CooToCsrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    opsgnn::coo_to_csr_detail::CooToCsrScatterKernel<int32_t> op;
    op.Init(rows, cols, data, indptr, outIndices, outData, rowSplit, tiling, &pipe);
    op.Process();
}

extern "C" __global__ __aicore__ void coo_to_csr_scatter_int64(
    __gm__ int64_t* rows, __gm__ int64_t* cols, __gm__ int64_t* data, __gm__ int64_t* indptr,
    __gm__ int64_t* outIndices, __gm__ int64_t* outData, __gm__ uint32_t* rowSplit,
    opsgnn::CooToCsrTilingData tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    opsgnn::coo_to_csr_detail::CooToCsrScatterKernel<int64_t> op;
    op.Init(rows, cols, data, indptr, outIndices, outData, rowSplit, tiling, &pipe);
    op.Process();
}

#endif  // OPS_GNN_COO_TO_CSR_KERNEL_H
