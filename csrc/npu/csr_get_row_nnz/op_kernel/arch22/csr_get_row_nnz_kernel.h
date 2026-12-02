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
namespace csr_get_row_nnz {

// Degree results are staged in UB and flushed with MTE copies: per-word GM
// stores from other-than-block-0 cores are not reliably visible on this stack.
constexpr uint32_t CSR_GET_ROW_NNZ_FLUSH_ELEMS = 1024;

// out[i] = indptr[rows[i] + 1] - indptr[rows[i]] for in-range rows, 0 otherwise.
// Each AIV owns the contiguous range [block * n / blocks, (block + 1) * n / blocks).
template <typename IdxT>
class CsrGetRowNnzKernel {
public:
    __aicore__ inline void Init(GM_ADDR indptr, GM_ADDR rows, GM_ADDR out, uint32_t n,
                                uint32_t numRows, AscendC::TPipe* pipe)
    {
        indptrPtr = reinterpret_cast<const __gm__ IdxT*>(indptr);
        rowsPtr = reinterpret_cast<const __gm__ IdxT*>(rows);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ IdxT*>(out), n);
        this->n = n;
        this->numRows = numRows;
        pipe->InitBuffer(outBuf, CSR_GET_ROW_NNZ_FLUSH_ELEMS * sizeof(IdxT));
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = AscendC::GetBlockNum();
        if (blocks == 0) {
            return;
        }
        const uint32_t chunk = (n + blocks - 1) / blocks;
        const uint32_t begin = AscendC::GetBlockIdx() * chunk;
        const uint32_t end = (begin + chunk > n) ? n : begin + chunk;
        if (begin >= end) {
            return;
        }
        AscendC::LocalTensor<IdxT> staging = outBuf.Get<IdxT>();
        uint32_t staged = 0;
        uint32_t flushed = 0;
        for (uint32_t i = begin; i < end; ++i) {
            const int64_t row = static_cast<int64_t>(rowsPtr[i]);
            IdxT degree = 0;
            if (row >= 0 && row < static_cast<int64_t>(numRows)) {
                degree = static_cast<IdxT>(indptrPtr[row + 1] - indptrPtr[row]);
            }
            staging.SetValue(staged, degree);
            ++staged;
            if (staged == CSR_GET_ROW_NNZ_FLUSH_ELEMS) {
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
                                 uint32_t count)
    {
        AscendC::DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(count * sizeof(IdxT));
        params.srcStride = 0;
        params.dstStride = 0;
        params.rsv = 0;
        AscendC::DataCopyPad(outGm[outIndex], staging, params);
    }

    const __gm__ IdxT* indptrPtr = nullptr;
    const __gm__ IdxT* rowsPtr = nullptr;
    AscendC::GlobalTensor<IdxT> outGm;
    uint32_t n = 0;
    uint32_t numRows = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf;
};

}  // namespace csr_get_row_nnz
}  // namespace ops_gnn

#define OPSGNN_DEFINE_CSR_GET_ROW_NNZ_KERNEL(indexType, functionName)                 \
    extern "C" __global__ __aicore__ void functionName(                               \
        GM_ADDR indptr, GM_ADDR rows, GM_ADDR out, uint32_t n, uint32_t numRows)      \
    {                                                                                 \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);                               \
        AscendC::TPipe pipe;                                                          \
        ops_gnn::csr_get_row_nnz::CsrGetRowNnzKernel<indexType> processor;            \
        processor.Init(indptr, rows, out, n, numRows, &pipe);                         \
        processor.Process();                                                          \
    }
