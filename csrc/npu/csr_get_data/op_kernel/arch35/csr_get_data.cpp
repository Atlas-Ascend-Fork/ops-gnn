/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRGetData: one SIMT thread per
// (row, col) query. The thread reads the row range straight from `indptr` and
// scans `indices` for the first equal column; a hit copies the entry value (or
// the global edge id) and every other query keeps the fill value.

#include "csr_get_data/op_kernel/common/csr_get_data_launch.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_get_data.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// Threads per AIV. One thread owns one query, so the grid is a flat query list
// strided by the launched block count.
constexpr uint32_t kCsrGetDataThreads = 256;

template <typename IdxT, typename ValT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetDataThreads) void QuerySimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ const ValT* data, __gm__ ValT* out, uint32_t numRows,
    uint32_t nnz, uint32_t numQueries, uint32_t rowStride, uint32_t colStride, ValT fill,
    uint32_t hasData)
{
    const int64_t threadNum = Simt::GetThreadNum();
    const int64_t blockNum = Simt::GetBlockNum();
    const int64_t global = static_cast<int64_t>(Simt::GetBlockIdx()) * threadNum +
                           static_cast<int64_t>(Simt::GetThreadIdx());
    const int64_t stride = blockNum * threadNum;

    for (int64_t query = global; query < static_cast<int64_t>(numQueries); query += stride) {
        const IdxT row = rows[rowStride == 0 ? 0 : query];
        const IdxT col = cols[colStride == 0 ? 0 : query];
        ValT value = fill;
        if (row >= 0 && static_cast<uint64_t>(row) < numRows) {
            const uint32_t rowId = static_cast<uint32_t>(row);
            const uint32_t begin = static_cast<uint32_t>(indptr[rowId]);
            const uint32_t end = static_cast<uint32_t>(indptr[rowId + 1]);
            for (uint32_t entry = begin; entry < end; ++entry) {
                if (indices[entry] == col) {
                    value = hasData != 0 ? data[entry] : static_cast<ValT>(entry);
                    break;
                }
            }
        }
        out[query] = value;
    }
}

template <typename IdxT, typename ValT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetDataKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ const ValT* data, __gm__ ValT* out, uint32_t numRows,
    uint32_t nnz, uint32_t numQueries, uint32_t rowLen, uint32_t colLen, uint32_t rowStride,
    uint32_t colStride, uint64_t fillBits, uint32_t hasData)
{
    (void)rowLen;
    (void)colLen;
    Simt::VF_CALL<QuerySimt<IdxT, ValT>>(
        Simt::Dim3{kCsrGetDataThreads}, indptr, indices, rows, cols, data, out, numRows, nnz,
        numQueries, rowStride, colStride, static_cast<ValT>(fillBits), hasData);
}

}  // namespace

namespace opsgnn {

template <typename IdxT, typename ValT>
void LaunchCsrGetData(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                      const IdxT* indices, const IdxT* rows, const IdxT* cols,
                      const void* data, void* out, uint32_t numRows, uint32_t nnz,
                      uint32_t numQueries, uint32_t rowLen, uint32_t colLen,
                      uint32_t rowStride, uint32_t colStride, uint64_t fillBits,
                      uint32_t hasData)
{
    CsrGetDataKernel<IdxT, ValT><<<blocks, nullptr, stream>>>(
        indptr, indices, rows, cols, static_cast<const ValT*>(data),
        static_cast<ValT*>(out), numRows, nnz, numQueries, rowLen, colLen, rowStride,
        colStride, fillBits, hasData);
}

OPSGNN_CSR_GET_DATA_INSTANTIATE_ALL();

}  // namespace opsgnn
