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
namespace csr_slice_rows {

// Contiguous range slice: ret[i] = indptr[start + i] - indptr[start].
// Boundary elements are independent, so every block owns a contiguous stripe;
// results are staged in UB and flushed with block copies because per-word GM
// stores from other-than-block-0 cores are not reliably visible.
constexpr uint32_t CSR_SLICE_ROWS_FLUSH_ELEMS = 1024;

template <typename IdxT>
class CsrSliceRowsRangeKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR outIndptr, uint32_t start,
                                uint32_t numRows, AscendC::TPipe* pipe)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), start + numRows + 1);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outIndptr), numRows + 1);
        this->start = start;
        this->count = numRows + 1;
        this->base = indptrGm.GetValue(start);
        pipe->InitBuffer(flushBuf, CSR_SLICE_ROWS_FLUSH_ELEMS * sizeof(IdxT));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0) {
            return;
        }
        const uint32_t chunk = (count + blocks - 1) / blocks;
        const uint32_t begin = AscendC::GetBlockIdx() * chunk;
        const uint32_t end = (begin + chunk > count) ? count : begin + chunk;
        if (begin >= end) {
            return;
        }
        AscendC::LocalTensor<IdxT> staging = flushBuf.Get<IdxT>();
        uint32_t staged = 0;
        uint32_t flushed = 0;
        for (uint32_t i = begin; i < end; ++i) {
            staging.SetValue(staged, static_cast<IdxT>(indptrGm.GetValue(start + i) - base));
            ++staged;
            if (staged == CSR_SLICE_ROWS_FLUSH_ELEMS) {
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
    __aicore__ inline void Flush(AscendC::LocalTensor<IdxT>& staging, uint32_t outIndex,
                                 uint32_t elements)
    {
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(elements * sizeof(IdxT));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        AscendC::DataCopyPad(outGm[outIndex], staging, params);
    }

    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> outGm;
    AscendC::TBuf<AscendC::TPosition::VECCALC> flushBuf;
    uint32_t start = 0;
    uint32_t count = 0;
    IdxT base = 0;
};

// Row-list slicing is split into two passes so the output can be allocated with
// its exact size: a repeated row contributes its entries again, so the worst
// case is not the matrix nnz. Both passes run on one block to keep the prefix
// sum ordered.
template <typename IdxT>
class CsrSliceRowsPrefixKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR rows, GM_ADDR outIndptr,
                                GM_ADDR totalOut, uint32_t count, uint32_t numRows)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), numRows + 1);
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), count);
        outIndptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outIndptr),
                                    static_cast<uint64_t>(count) + 1ULL);
        totalGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(totalOut), 1);
        this->count = count;
        this->numRows = numRows;
    }

    __aicore__ inline void Process()
    {
        // Repeated rows can make the result much larger than the matrix nnz, so
        // accumulate in int64: an int32 accumulator would wrap and the host
        // would size the output from a truncated value.
        int64_t total = 0;
        outIndptrGm.SetValue(0, 0);
        for (uint32_t i = 0; i < count; ++i) {
            const int64_t row = static_cast<int64_t>(rowsGm.GetValue(i));
            int64_t length = 0;
            if (row >= 0 && row < static_cast<int64_t>(numRows)) {
                length = static_cast<int64_t>(indptrGm.GetValue(static_cast<uint32_t>(row) + 1)) -
                         static_cast<int64_t>(indptrGm.GetValue(static_cast<uint32_t>(row)));
            }
            total += length;
            outIndptrGm.SetValue(i + 1, static_cast<IdxT>(total));
        }
        totalGm.SetValue(0, total);
    }

private:
    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<IdxT> outIndptrGm;
    AscendC::GlobalTensor<int64_t> totalGm;
    uint32_t count = 0;
    uint32_t numRows = 0;
};

template <typename IdxT>
class CsrSliceRowsCopyKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR indices, GM_ADDR dataOrNull,
                                GM_ADDR rows, GM_ADDR outIndptr, GM_ADDR outIndices,
                                GM_ADDR outData, uint32_t count, uint32_t numRows,
                                uint32_t hasData)
    {
        indptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indptr), numRows + 1);
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(indices));
        if (hasData != 0) {
            dataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(dataOrNull));
        }
        rowsGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(rows), count);
        outIndptrGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outIndptr),
                                    static_cast<uint64_t>(count) + 1ULL);
        outIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outIndices));
        outDataGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(outData));
        this->count = count;
        this->numRows = numRows;
        this->hasData = hasData;
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < count; ++i) {
            const int64_t row = static_cast<int64_t>(rowsGm.GetValue(i));
            if (row < 0 || row >= static_cast<int64_t>(numRows)) {
                continue;
            }
            // 64-bit offsets keep the copy correct when an int64 indptr expands
            // past the 32-bit element range through repeated rows.
            const uint64_t start = static_cast<uint64_t>(
                static_cast<int64_t>(indptrGm.GetValue(static_cast<uint32_t>(row))));
            const uint64_t stop = static_cast<uint64_t>(
                static_cast<int64_t>(indptrGm.GetValue(static_cast<uint32_t>(row) + 1)));
            uint64_t dst = static_cast<uint64_t>(
                static_cast<int64_t>(outIndptrGm.GetValue(i)));
            for (uint64_t p = start; p < stop; ++p) {
                outIndicesGm.SetValue(dst, indicesGm.GetValue(p));
                if (hasData != 0) {
                    outDataGm.SetValue(dst, dataGm.GetValue(p));
                } else {
                    outDataGm.SetValue(dst, static_cast<IdxT>(p));
                }
                ++dst;
            }
        }
    }

private:
    AscendC::GlobalTensor<IdxT> indptrGm;
    AscendC::GlobalTensor<IdxT> indicesGm;
    AscendC::GlobalTensor<IdxT> dataGm;
    AscendC::GlobalTensor<IdxT> rowsGm;
    AscendC::GlobalTensor<IdxT> outIndptrGm;
    AscendC::GlobalTensor<IdxT> outIndicesGm;
    AscendC::GlobalTensor<IdxT> outDataGm;
    uint32_t count = 0;
    uint32_t numRows = 0;
    uint32_t hasData = 0;
};

}  // namespace csr_slice_rows
}  // namespace ops_gnn

#define OPSGNN_DEFINE_CSR_SLICE_ROWS_RANGE_KERNEL(indexType, functionName)                \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR indptr, GM_ADDR outIndptr, \
                                                       uint32_t start, uint32_t numRows)  \
    {                                                                                     \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                   \
        AscendC::TPipe pipe;                                                              \
        ops_gnn::csr_slice_rows::CsrSliceRowsRangeKernel<indexType> processor;            \
        processor.Init(indptr, outIndptr, start, numRows, &pipe);                         \
        processor.Process();                                                              \
    }

#define OPSGNN_DEFINE_CSR_SLICE_ROWS_PREFIX_KERNEL(indexType, functionName)                 \
    extern "C" __global__ __aicore__ void functionName(GM_ADDR indptr, GM_ADDR rows,        \
                                                       GM_ADDR outIndptr, GM_ADDR totalOut, \
                                                       uint32_t count, uint32_t numRows)    \
    {                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                     \
        AscendC::TPipe pipe;                                                                \
        ops_gnn::csr_slice_rows::CsrSliceRowsPrefixKernel<indexType> processor;             \
        processor.Init(indptr, rows, outIndptr, totalOut, count, numRows);                  \
        processor.Process();                                                                \
    }

#define OPSGNN_DEFINE_CSR_SLICE_ROWS_COPY_KERNEL(indexType, functionName)                    \
    extern "C" __global__ __aicore__ void functionName(                                     \
        GM_ADDR indptr, GM_ADDR indices, GM_ADDR dataOrNull, GM_ADDR rows,                  \
        GM_ADDR outIndptr, GM_ADDR outIndices, GM_ADDR outData, uint32_t count,             \
        uint32_t numRows, uint32_t hasData)                                                 \
    {                                                                                       \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                                     \
        AscendC::TPipe pipe;                                                                \
        ops_gnn::csr_slice_rows::CsrSliceRowsCopyKernel<indexType> processor;               \
        processor.Init(indptr, indices, dataOrNull, rows, outIndptr, outIndices, outData,   \
                       count, numRows, hasData);                                            \
        processor.Process();                                                                \
    }
