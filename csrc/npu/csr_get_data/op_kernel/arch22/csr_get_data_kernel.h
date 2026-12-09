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
namespace csr_get_data {

// Each block owns a contiguous stripe of the output and keeps the queries in
// order. Results are staged in UB and flushed in batches with block copies, so
// one DataCopyPad carries CSR_GET_DATA_FLUSH_ELEMS results instead of issuing
// that many scalar GM stores.
constexpr uint32_t CSR_GET_DATA_FLUSH_ELEMS = 1024;

// The scalar pipe and the copy pipes only see each other's results through an
// explicit flag; a plain PipeBarrier is not enough for these transitions.
template <AscendC::HardEvent Event>
__aicore__ inline void Sync()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

template <typename IdxT, typename ValT>
class CsrGetDataKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols,
                                GM_ADDR dataOrNull, GM_ADDR out, uint32_t numRows,
                                uint32_t nnz, uint32_t numQueries, uint32_t rowLen,
                                uint32_t colLen, uint32_t rowStride, uint32_t colStride,
                                uint64_t fillBits, uint32_t hasData, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr),
                                 static_cast<uint64_t>(numRows) + 1ULL);
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices), nnz);
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), rowLen);
        colsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(cols), colLen);
        if (hasData != 0) {
            dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(dataOrNull), nnz);
        }
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ ValT*>(out), numQueries);
        this->numRows = numRows;
        this->numQueries = numQueries;
        this->rowStride = rowStride;
        this->colStride = colStride;
        this->fill = static_cast<ValT>(fillBits);
        this->hasData = hasData;
        pipe->InitBuffer(flushBuf, CSR_GET_DATA_FLUSH_ELEMS * sizeof(ValT));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0 || numQueries == 0) {
            return;
        }
        const uint32_t chunk = static_cast<uint32_t>(
            (static_cast<uint64_t>(numQueries) + blocks - 1) / blocks);
        const uint64_t blockBegin = static_cast<uint64_t>(AscendC::GetBlockIdx()) * chunk;
        if (blockBegin >= numQueries) {
            return;
        }
        const uint32_t begin = static_cast<uint32_t>(blockBegin);
        const uint32_t remaining = numQueries - begin;
        const uint32_t count = chunk < remaining ? chunk : remaining;

        AscendC::LocalTensor<ValT> staging = flushBuf.Get<ValT>();
        uint32_t staged = 0;
        uint32_t flushed = 0;
        for (uint32_t i = 0; i < count; ++i) {
            staging.SetValue(staged, Query(begin + i));
            ++staged;
            if (staged == CSR_GET_DATA_FLUSH_ELEMS) {
                Flush(staging, begin + flushed, staged);
                flushed += staged;
                staged = 0;
            }
        }
        if (staged > 0) {
            Flush(staging, begin + flushed, staged);
        }
    }

private:
    // First matching entry of the row, or the fill value for a miss and for a
    // row outside [0, numRows). `indices` is scanned because the CSR contract
    // does not require sorted columns.
    __aicore__ inline ValT Query(uint32_t query)
    {
        const uint32_t rowIdx = rowStride == 0 ? 0 : query;
        const uint32_t colIdx = colStride == 0 ? 0 : query;
        const IdxT row = rowsGm.GetValue(rowIdx);
        if (row < 0 || static_cast<uint64_t>(row) >= numRows) {
            return fill;
        }
        const IdxT col = colsGm.GetValue(colIdx);
        const uint32_t rowId = static_cast<uint32_t>(row);
        const uint32_t begin = static_cast<uint32_t>(indptrGm.GetValue(rowId));
        const uint32_t end = static_cast<uint32_t>(indptrGm.GetValue(rowId + 1));
        for (uint32_t entry = begin; entry < end; ++entry) {
            if (indicesGm.GetValue(entry) == col) {
                return hasData != 0 ? dataGm.GetValue(entry) : static_cast<ValT>(entry);
            }
        }
        return fill;
    }

    __aicore__ inline void Flush(AscendC::LocalTensor<ValT>& staging, uint32_t outIndex,
                                 uint32_t elements)
    {
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(elements * sizeof(ValT));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        // The staging buffer is filled by scalar stores, so the outbound copy
        // must wait for the scalar pipe; the next flush overwrites the same
        // buffer, so it must wait for this copy to finish reading it.
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(outGm[outIndex], staging, params);
        Sync<AscendC::HardEvent::MTE3_S>();
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> indicesGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<IdxT> colsGm;
    AscendC::GlobalTensor<ValT> dataGm;
    AscendC::GlobalTensor<ValT> outGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> flushBuf;
    uint32_t numRows = 0;
    uint32_t numQueries = 0;
    uint32_t rowStride = 1;
    uint32_t colStride = 1;
    ValT fill = 0;
    uint32_t hasData = 0;
};

}  // namespace csr_get_data
}  // namespace ops_gnn

#define OPSGNN_DEFINE_CSR_GET_DATA_KERNEL(indexType, valueType, functionName)                     \
    extern "C" __global__ __aicore__ void functionName(                                          \
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR rows, GM_ADDR cols, GM_ADDR data, GM_ADDR out,  \
        uint32_t numRows, uint32_t nnz, uint32_t numQueries, uint32_t rowLen, uint32_t colLen,   \
        uint32_t rowStride, uint32_t colStride, uint64_t fillBits, uint32_t hasData)             \
    {                                                                                            \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                          \
        AscendC::TPipe pipe;                                                                     \
        ops_gnn::csr_get_data::CsrGetDataKernel<indexType, valueType> processor;                 \
        processor.Init(indptr, indices, rows, cols, data, out, numRows, nnz, numQueries, rowLen, \
                       colLen, rowStride, colStride, fillBits, hasData, &pipe);                  \
        processor.Process();                                                                     \
    }
