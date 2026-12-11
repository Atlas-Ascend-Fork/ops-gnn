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

#include "kernel_operator.h"

namespace ops_gnn {
namespace csr_get_data_and_indices {

// Staging width of one flush. Every array a pass publishes is written from the
// scalar pipe, and a per-word GM store from an AIV other than block 0 is not
// reliably visible to the next launch, so the results are staged in UB and
// flushed with block copies of this many elements.
constexpr uint32_t CSR_GET_DATA_AND_INDICES_STAGE_ELEMS = 1024;

// One cache line is the smallest staging buffer a block copy can read from.
constexpr uint32_t CSR_GET_DATA_AND_INDICES_LINE_BYTES = 32;

// The scalar pipe and the copy pipes only see each other's results through an
// explicit flag; a plain PipeBarrier is not enough for these transitions.
template <AscendC::HardEvent Event>
__aicore__ inline void Sync()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

// Appends values of one type to a position of a GM array through a UB tile. The
// tile is flushed with one block copy whenever it fills up and once more at the
// end of the pass.
template <typename T>
class StagedRun {
public:
    __aicore__ inline void Init(AscendC::TBuf<AscendC::TPosition::VECCALC>* buffer, uint32_t elements)
    {
        tile = buffer->Get<T>();
        capacity = elements;
    }

    __aicore__ inline void Bind(const AscendC::GlobalTensor<T>& destination, int64_t start)
    {
        target = destination;
        written = start;
        staged = 0;
    }

    __aicore__ inline void Push(T value)
    {
        tile.SetValue(staged, value);
        ++staged;
        if (staged == capacity) {
            Flush();
        }
    }

    __aicore__ inline void Flush()
    {
        if (staged == 0) {
            return;
        }
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(staged * sizeof(T));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        // The tile is filled by scalar stores, so the outbound copy must wait for
        // the scalar pipe; the next flush overwrites the tile, so it must wait
        // for this copy to finish reading it.
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(target[written], tile, params);
        Sync<AscendC::HardEvent::MTE3_S>();
        written += staged;
        staged = 0;
    }

private:
    AscendC::LocalTensor<T> tile;
    AscendC::GlobalTensor<T> target;
    uint32_t capacity = 0;
    uint32_t staged = 0;
    int64_t written = 0;
};

// Stage 1: match sum of this AIV. Queries are striped over the blocks in query
// order, so the per-block sums can be scanned into the output bases and every
// query reaches the copy pass through the base of its own block; arch22 therefore
// never needs the per-query counts of stage 1 and leaves the `lengths` scratch of
// the shared launch contract untouched.
template <typename IdxT>
class CsrGetDataAndIndicesCountKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols,
                                GM_ADDR lengths, GM_ADDR laneSums, uint32_t count, uint32_t numRows,
                                uint32_t rowStride, uint32_t colStride, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr));
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices));
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows));
        colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols));
        // arch22 places a query through the base of its block, so the query-length
        // half of the contract is unused here and the caller passes no buffer.
        (void)lengths;
        sumsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneSums),
                               AscendC::GetBlockNum());
        this->count = count;
        this->numRows = numRows;
        this->rowStride = rowStride;
        this->colStride = colStride;
        pipe->InitBuffer(sumBuf, CSR_GET_DATA_AND_INDICES_LINE_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0) {
            return;
        }
        const uint32_t stripe = static_cast<uint32_t>(
            (static_cast<uint64_t>(count) + blocks - 1) / blocks);
        const uint64_t blockBegin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * stripe;
        const uint32_t begin =
            blockBegin < count ? static_cast<uint32_t>(blockBegin) : count;
        const uint64_t blockEnd = blockBegin + stripe;
        const uint32_t end = blockEnd < count ? static_cast<uint32_t>(blockEnd) : count;
        // Every AIV publishes its sum, including the ones whose stripe is empty
        // because the grid is larger than the query list; the scan of stage 2
        // reads one slot per AIV and must not see an uninitialized word.
        PublishSum(CountQueries(begin, end));
    }

private:
    // Match sum of the queries in [begin, end).
    __aicore__ inline int64_t CountQueries(uint32_t begin, uint32_t end)
    {
        int64_t running = 0;
        for (uint32_t i = begin; i < end; ++i) {
            running += CountQuery(i);
        }
        return running;
    }

    // Matching entries of one query; a row outside the matrix matches nothing.
    __aicore__ inline int64_t CountQuery(uint32_t index)
    {
        const int64_t row = static_cast<int64_t>(rowsGm.GetValue(index * rowStride));
        if (row < 0 || row >= static_cast<int64_t>(numRows)) {
            return 0;
        }
        const uint32_t rowId = static_cast<uint32_t>(row);
        const IdxT col = colsGm.GetValue(index * colStride);
        const int64_t first = static_cast<int64_t>(indptrGm.GetValue(rowId));
        const int64_t stop = static_cast<int64_t>(indptrGm.GetValue(rowId + 1));
        int64_t matched = 0;
        for (int64_t entry = first; entry < stop; ++entry) {
            if (indicesGm.GetValue(entry) == col) {
                ++matched;
            }
        }
        return matched;
    }

    // A single 64-bit word per AIV, so the scan of stage 2 stays small.
    __aicore__ inline void PublishSum(int64_t sum)
    {
        AscendC::LocalTensor<int64_t> sumTile = sumBuf.Get<int64_t>();
        sumTile.SetValue(0, sum);
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(sizeof(int64_t));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(sumsGm[AscendC::GetBlockIdx()], sumTile, params);
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> indicesGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<IdxT> colsGm;
    AscendC::GlobalTensor<int64_t> sumsGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    uint32_t count = 0;
    uint32_t numRows = 0;
    uint32_t rowStride = 1;
    uint32_t colStride = 1;
};

// Stage 2: exclusive scan of the per-block sums. One AIV walks the blocks in
// order, so block t starts after every match of blocks 0..t-1.
class CsrGetDataAndIndicesBasesKernel {
public:
    __aicore__ inline void Init(GM_ADDR laneSums, GM_ADDR laneBases, GM_ADDR total, uint32_t lanes)
    {
        sumsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneSums), lanes);
        basesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneBases), lanes);
        totalGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(total), 1);
        this->lanes = lanes;
    }

    __aicore__ inline void Process()
    {
        if (AscendC::GetBlockIdx() != 0) {
            return;
        }
        int64_t running = 0;
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            basesGm.SetValue(lane, running);
            running += sumsGm.GetValue(lane);
        }
        totalGm.SetValue(0, running);
    }

private:
    AscendC::GlobalTensor<int64_t> sumsGm;
    AscendC::GlobalTensor<int64_t> basesGm;
    AscendC::GlobalTensor<int64_t> totalGm;
    uint32_t lanes = 0;
};

// Stage 3: replay every query of this AIV and append its matches to the output.
// The matches of the stripe are contiguous because the local offsets of stage 1
// are cumulative, so one binding at the block base covers the whole stripe.
template <typename IdxT, typename ValT>
class CsrGetDataAndIndicesCopyKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols,
                                GM_ADDR lengths, GM_ADDR laneBases, GM_ADDR dataOrNull,
                                GM_ADDR outEdge, GM_ADDR outData, uint32_t count, uint32_t numRows,
                                uint32_t rowStride, uint32_t colStride, uint32_t hasData,
                                uint32_t outElems, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr));
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices));
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows));
        colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols));
        // The copy pass replays each query of its stripe in storage order, so it
        // only needs the base of the block; the query lengths of stage 1 are not
        // read here and the caller passes no buffer.
        (void)lengths;
        basesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneBases),
                                AscendC::GetBlockNum());
        if (hasData != 0) {
            dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(dataOrNull));
        }
        edgeGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outEdge), outElems);
        valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(outData), outElems);
        this->count = count;
        this->numRows = numRows;
        this->rowStride = rowStride;
        this->colStride = colStride;
        this->hasData = hasData;
        pipe->InitBuffer(edgeBuf, CSR_GET_DATA_AND_INDICES_STAGE_ELEMS * sizeof(IdxT));
        pipe->InitBuffer(valueBuf, CSR_GET_DATA_AND_INDICES_STAGE_ELEMS * sizeof(ValT));
        edges.Init(&edgeBuf, CSR_GET_DATA_AND_INDICES_STAGE_ELEMS);
        values.Init(&valueBuf, CSR_GET_DATA_AND_INDICES_STAGE_ELEMS);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0 || count == 0) {
            return;
        }
        const uint32_t stripe = static_cast<uint32_t>(
            (static_cast<uint64_t>(count) + blocks - 1) / blocks);
        const uint64_t blockBegin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * stripe;
        if (blockBegin >= count) {
            return;
        }
        const uint32_t begin = static_cast<uint32_t>(blockBegin);
        const uint64_t blockEnd = blockBegin + stripe;
        const uint32_t end = blockEnd < count ? static_cast<uint32_t>(blockEnd) : count;
        const int64_t base = basesGm.GetValue(AscendC::GetBlockIdx());
        edges.Bind(edgeGm, base);
        values.Bind(valueGm, base);
        CopyQueries(begin, end);
        edges.Flush();
        values.Flush();
    }

private:
    __aicore__ inline void CopyQueries(uint32_t begin, uint32_t end)
    {
        for (uint32_t i = begin; i < end; ++i) {
            CopyQuery(i);
        }
    }

    // One query: append every matching entry of its row range.
    __aicore__ inline void CopyQuery(uint32_t index)
    {
        const int64_t row = static_cast<int64_t>(rowsGm.GetValue(index * rowStride));
        if (row < 0 || row >= static_cast<int64_t>(numRows)) {
            return;
        }
        const uint32_t rowId = static_cast<uint32_t>(row);
        const IdxT col = colsGm.GetValue(index * colStride);
        const int64_t first = static_cast<int64_t>(indptrGm.GetValue(rowId));
        const int64_t stop = static_cast<int64_t>(indptrGm.GetValue(rowId + 1));
        for (int64_t entry = first; entry < stop; ++entry) {
            if (indicesGm.GetValue(entry) != col) {
                continue;
            }
            edges.Push(static_cast<IdxT>(entry));
            values.Push(hasData != 0 ? dataGm.GetValue(entry) : static_cast<ValT>(entry));
        }
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> indicesGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<IdxT> colsGm;
    AscendC::GlobalTensor<int64_t> basesGm;
    AscendC::GlobalTensor<ValT> dataGm;
    AscendC::GlobalTensor<IdxT> edgeGm;
    AscendC::GlobalTensor<ValT> valueGm;
    StagedRun<IdxT> edges;
    StagedRun<ValT> values;
    AscendC::TBuf<AscendC::TPosition::VECCALC> edgeBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> valueBuf;
    uint32_t count = 0;
    uint32_t numRows = 0;
    uint32_t rowStride = 1;
    uint32_t colStride = 1;
    uint32_t hasData = 0;
};

}  // namespace csr_get_data_and_indices
}  // namespace ops_gnn

#define OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COUNT_KERNEL(indexType, functionName)               \
    extern "C" __global__ __aicore__ void functionName(                                            \
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR lengths,               \
        GM_ADDR laneSums, uint32_t count, uint32_t numRows, uint32_t rowStride, uint32_t colStride) \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                             \
        AscendC::TPipe pipe;                                                                       \
        ops_gnn::csr_get_data_and_indices::CsrGetDataAndIndicesCountKernel<indexType> processor;    \
        processor.Init(indptr, indices, rows, cols, lengths, laneSums, count, numRows, rowStride,   \
                       colStride, &pipe);                                                          \
        processor.Process();                                                                       \
    }

#define OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_BASES_KERNEL(functionName)                          \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR laneSums, GM_ADDR laneBases,        \
                                                       GM_ADDR total, uint32_t lanes)              \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                             \
        ops_gnn::csr_get_data_and_indices::CsrGetDataAndIndicesBasesKernel processor;              \
        processor.Init(laneSums, laneBases, total, lanes);                                         \
        processor.Process();                                                                       \
    }

#define OPSGNN_DEFINE_CSR_GET_DATA_AND_INDICES_COPY_KERNEL(indexType, valueType, functionName)     \
    extern "C" __global__ __aicore__ void functionName(                                            \
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR lengths,               \
        GM_ADDR laneBases, GM_ADDR data, GM_ADDR outEdge, GM_ADDR outData, uint32_t count,          \
        uint32_t numRows, uint32_t rowStride, uint32_t colStride, uint32_t hasData,                 \
        uint32_t outElems)                                                                          \
    {                                                                                              \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                             \
        AscendC::TPipe pipe;                                                                       \
        ops_gnn::csr_get_data_and_indices::CsrGetDataAndIndicesCopyKernel<indexType, valueType>     \
            processor;                                                                             \
        processor.Init(indptr, indices, rows, cols, lengths, laneBases, data, outEdge, outData,     \
                       count, numRows, rowStride, colStride, hasData, outElems, &pipe);             \
        processor.Process();                                                                       \
    }
