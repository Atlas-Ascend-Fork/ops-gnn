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
namespace csr_get_row_data {

// Row lengths are 64-bit because the concatenated output can exceed the nnz of
// the matrix when a row id repeats, so one input row cannot be described by a
// 32-bit offset once it is written twice.
constexpr uint32_t CSR_GET_ROW_DATA_LENGTH_ELEMS = 1024;

// Copy staging of one AIV. A row longer than the staging buffer is copied in
// several block copies; the largest element type (8 bytes) still leaves 1024
// elements per transfer.
constexpr uint32_t CSR_GET_ROW_DATA_STAGE_BYTES = 8192;

// One cache line is the smallest staging buffer a block copy can read from.
constexpr uint32_t CSR_GET_ROW_DATA_LINE_BYTES = 32;

// The scalar pipe and the copy pipes only see each other's results through an
// explicit flag; a plain PipeBarrier is not enough for these transitions.
template <AscendC::HardEvent Event>
__aicore__ inline void Sync()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

// Stage 1: entry count of every requested row plus this AIV's sum.
//
// Every AIV owns a contiguous stripe of the query list, so the stripes tile
// [0, count) without overlap and the per-lane sums can be scanned in order.
// Results are staged in UB and flushed with block copies: a per-word GM store
// from an AIV other than block 0 is not reliably visible to the next launch.
template <typename IdxT>
class CsrGetRowDataCountKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR rows, GM_ADDR lengths, GM_ADDR laneSums,
                                uint32_t count, uint32_t numRows, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr),
                                 static_cast<uint64_t>(numRows) + 1ULL);
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), count);
        lengthsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(lengths), count);
        sumsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneSums),
                               AscendC::GetBlockNum());
        this->count = count;
        this->numRows = numRows;
        pipe->InitBuffer(lengthBuf, CSR_GET_ROW_DATA_LENGTH_ELEMS * sizeof(int64_t));
        pipe->InitBuffer(sumBuf, CSR_GET_ROW_DATA_LINE_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0) {
            return;
        }
        const uint32_t chunk = (count + blocks - 1) / blocks;
        const uint64_t blockBegin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * chunk;
        const uint32_t begin = blockBegin < count ? static_cast<uint32_t>(blockBegin) : count;
        const uint64_t blockEnd = blockBegin + chunk;
        const uint32_t end = blockEnd < count ? static_cast<uint32_t>(blockEnd) : count;
        PublishSum(CountStripe(begin, end));
    }

private:
    // Entry counts of the queries in [begin, end) and their sum. The lengths are
    // flushed through the staging buffer in 1024-element blocks.
    __aicore__ inline int64_t CountStripe(uint32_t begin, uint32_t end)
    {
        AscendC::LocalTensor<int64_t> staging = lengthBuf.Get<int64_t>();
        int64_t sum = 0;
        uint32_t staged = 0;
        uint32_t flushed = 0;
        for (uint32_t i = begin; i < end; ++i) {
            const int64_t length = RowLength(i);
            sum += length;
            staging.SetValue(staged, length);
            ++staged;
            if (staged == CSR_GET_ROW_DATA_LENGTH_ELEMS) {
                Flush(staging, begin + flushed, staged);
                flushed += staged;
                staged = 0;
            }
        }
        if (staged > 0) {
            Flush(staging, begin + flushed, staged);
        }
        return sum;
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

    // Stored entries of the query at `index`, or 0 for an id outside the matrix.
    __aicore__ inline int64_t RowLength(uint32_t index)
    {
        const int64_t row = static_cast<int64_t>(rowsGm.GetValue(index));
        if (row < 0 || row >= static_cast<int64_t>(numRows)) {
            return 0;
        }
        const uint32_t rowId = static_cast<uint32_t>(row);
        return static_cast<int64_t>(indptrGm.GetValue(rowId + 1)) -
               static_cast<int64_t>(indptrGm.GetValue(rowId));
    }

    __aicore__ inline void Flush(AscendC::LocalTensor<int64_t>& staging, uint32_t outIndex,
                                 uint32_t elements)
    {
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(elements * sizeof(int64_t));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        // The staging buffer is filled by scalar stores, so the outbound copy
        // must wait for the scalar pipe; the next flush overwrites the same
        // buffer, so it must wait for this copy to finish reading it.
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(lengthsGm[outIndex], staging, params);
        Sync<AscendC::HardEvent::MTE3_S>();
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<int64_t> lengthsGm;
    AscendC::GlobalTensor<int64_t> sumsGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> lengthBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumBuf;
    uint32_t count = 0;
    uint32_t numRows = 0;
};

// Stage 2: exclusive scan of the per-lane sums. One AIV walks the lanes in
// order, so lane t starts after every row of lanes 0..t-1.
class CsrGetRowDataBasesKernel {
public:
    __aicore__ inline void Init(GM_ADDR laneSums, GM_ADDR laneBases, GM_ADDR total,
                                uint32_t lanes)
    {
        sumsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneSums), lanes);
        basesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneBases), lanes);
        totalGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(total), 1);
        this->lanes = lanes;
    }

    __aicore__ inline void Process()
    {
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

// Stage 3: copy the entries of every row into its slice of the concatenated
// output. Each AIV owns the same query stripe as stage 1 and starts at the base
// of that stripe, so the output order is the order of `rows`.
template <typename IdxT, typename ValT>
class CsrGetRowDataCopyKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR dataOrNull, GM_ADDR rows, GM_ADDR lengths,
                                GM_ADDR laneBases, GM_ADDR out, uint32_t count, uint32_t numRows,
                                uint32_t hasData, uint32_t outElems, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr),
                                 static_cast<uint64_t>(numRows) + 1ULL);
        if (hasData != 0) {
            dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(dataOrNull));
        }
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), count);
        lengthsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(lengths), count);
        basesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(laneBases),
                                AscendC::GetBlockNum());
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(out), outElems);
        this->count = count;
        this->numRows = numRows;
        this->hasData = hasData;
        this->stageElems = CSR_GET_ROW_DATA_STAGE_BYTES / sizeof(ValT);
        pipe->InitBuffer(stageBuf, CSR_GET_ROW_DATA_STAGE_BYTES);
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0) {
            return;
        }
        const uint32_t chunk = (count + blocks - 1) / blocks;
        const uint64_t blockBegin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * chunk;
        if (blockBegin >= count) {
            return;
        }
        const uint32_t begin = static_cast<uint32_t>(blockBegin);
        const uint64_t blockEnd = blockBegin + chunk;
        const uint32_t end = blockEnd < count ? static_cast<uint32_t>(blockEnd) : count;
        stage = stageBuf.Get<ValT>();
        // The stripe starts at its own base, so the output order is the order of
        // `rows` once every AIV has written its slice.
        CopyStripe(begin, end, basesGm.GetValue(AscendC::GetBlockIdx()));
    }

private:
    // Copies the rows of [begin, end) into the output slice that starts at
    // `cursor` and returns the cursor after the last copied entry.
    __aicore__ inline int64_t CopyStripe(uint32_t begin, uint32_t end, int64_t cursor)
    {
        for (uint32_t i = begin; i < end; ++i) {
            const int64_t length = lengthsGm.GetValue(i);
            if (length <= 0) {
                continue;
            }
            const int64_t row = static_cast<int64_t>(rowsGm.GetValue(i));
            if (row < 0 || row >= static_cast<int64_t>(numRows)) {
                continue;
            }
            const int64_t source = static_cast<int64_t>(indptrGm.GetValue(static_cast<uint32_t>(row)));
            cursor = CopyRow(source, length, cursor);
        }
        return cursor;
    }

    // Copies one row in staging-sized chunks; a row longer than the staging
    // buffer therefore takes several block copies.
    __aicore__ inline int64_t CopyRow(int64_t source, int64_t length, int64_t cursor)
    {
        for (int64_t done = 0; done < length;) {
            const int64_t left = length - done;
            const uint32_t take = left < static_cast<int64_t>(stageElems)
                                      ? static_cast<uint32_t>(left)
                                      : stageElems;
            if (hasData != 0) {
                StageValues(source + done, take);
            } else {
                StageEdgeIds(source + done, take);
            }
            AscendC::DataCopyExtParams params;
            params.blockCount = 1;
            params.blockLen = static_cast<uint32_t>(take * sizeof(ValT));
            params.srcStride = 0;
            params.dstStride = 0;
            params.rsv = 0;
            AscendC::DataCopyPad(outGm[cursor], stage, params);
            // The store must finish before the next row overwrites the staging
            // buffer; on the value path the load additionally has to finish
            // before the store reads it.
            if (hasData != 0) {
                Sync<AscendC::HardEvent::MTE3_MTE2>();
            } else {
                Sync<AscendC::HardEvent::MTE3_S>();
            }
            cursor += static_cast<int64_t>(take);
            done += static_cast<int64_t>(take);
        }
        return cursor;
    }

    // Stream one contiguous value run into the staging buffer.
    __aicore__ inline void StageValues(int64_t source, uint32_t elements)
    {
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(elements * sizeof(ValT));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        AscendC::DataCopyPadExtParams<ValT> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(stage, dataGm[source], params, pad);
        Sync<AscendC::HardEvent::MTE2_MTE3>();
    }

    // Without an input `data` the output is the global edge id of every entry;
    // the ids are produced by the scalar pipe and staged for one block copy.
    __aicore__ inline void StageEdgeIds(int64_t source, uint32_t elements)
    {
        for (uint32_t i = 0; i < elements; ++i) {
            stage.SetValue(i, static_cast<ValT>(source + static_cast<int64_t>(i)));
        }
        Sync<AscendC::HardEvent::S_MTE3>();
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<ValT> dataGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<int64_t> lengthsGm;
    AscendC::GlobalTensor<int64_t> basesGm;
    AscendC::GlobalTensor<ValT> outGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stageBuf;
    AscendC::LocalTensor<ValT> stage;
    uint32_t count = 0;
    uint32_t numRows = 0;
    uint32_t hasData = 0;
    uint32_t stageElems = 0;
};

}  // namespace csr_get_row_data
}  // namespace ops_gnn

#define OPSGNN_DEFINE_CSR_GET_ROW_DATA_COUNT_KERNEL(indexType, functionName)                     \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR indptr, GM_ADDR rows,             \
                                                       GM_ADDR lengths, GM_ADDR laneSums,        \
                                                       uint32_t count, uint32_t numRows)         \
    {                                                                                           \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                          \
        AscendC::TPipe pipe;                                                                     \
        ops_gnn::csr_get_row_data::CsrGetRowDataCountKernel<indexType> processor;                \
        processor.Init(indptr, rows, lengths, laneSums, count, numRows, &pipe);                  \
        processor.Process();                                                                     \
    }

#define OPSGNN_DEFINE_CSR_GET_ROW_DATA_BASES_KERNEL(functionName)                                \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR laneSums, GM_ADDR laneBases,      \
                                                       GM_ADDR total, uint32_t lanes)            \
    {                                                                                            \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                           \
        ops_gnn::csr_get_row_data::CsrGetRowDataBasesKernel processor;                            \
        processor.Init(laneSums, laneBases, total, lanes);                                        \
        processor.Process();                                                                      \
    }

#define OPSGNN_DEFINE_CSR_GET_ROW_DATA_COPY_KERNEL(indexType, valueType, functionName)            \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR indptr, GM_ADDR data, GM_ADDR rows, \
                                                       GM_ADDR lengths, GM_ADDR laneBases,         \
                                                       GM_ADDR out, uint32_t count,                \
                                                       uint32_t numRows, uint32_t hasData,         \
                                                       uint32_t outElems)                          \
    {                                                                                            \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                           \
        AscendC::TPipe pipe;                                                                      \
        ops_gnn::csr_get_row_data::CsrGetRowDataCopyKernel<indexType, valueType> processor;        \
        processor.Init(indptr, data, rows, lengths, laneBases, out, count, numRows, hasData,       \
                       outElems, &pipe);                                                          \
        processor.Process();                                                                      \
    }
