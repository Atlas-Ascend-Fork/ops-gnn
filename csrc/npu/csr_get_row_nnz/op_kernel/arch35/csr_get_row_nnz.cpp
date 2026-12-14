/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRGetRowNnz: one SIMT thread per
// requested id. The thread reads the two boundaries of its row straight from
// `indptr` and writes the difference, or 0 when the id falls outside the
// matrix. Every id is independent, so the grid is simply the flat id list
// strided by the launched thread count.

#include "csr_get_row_nnz/op_kernel/common/csr_get_row_nnz_launch.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_get_row_nnz.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// Threads per AIV. One thread owns one id, so the grid is a flat id list
// strided by the launched thread count.
constexpr uint32_t kCsrGetRowNnzThreads = 256;

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetRowNnzThreads) void CountSimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ IdxT* out, uint32_t count,
    uint32_t numRows)
{
    const int64_t threadNum = Simt::GetThreadNum();
    const int64_t blockNum = Simt::GetBlockNum();
    const int64_t global = static_cast<int64_t>(Simt::GetBlockIdx()) * threadNum +
                           static_cast<int64_t>(Simt::GetThreadIdx());
    const int64_t stride = blockNum * threadNum;

    for (int64_t query = global; query < static_cast<int64_t>(count); query += stride) {
        const int64_t row = static_cast<int64_t>(rows[query]);
        IdxT degree = 0;
        if (row >= 0 && row < static_cast<int64_t>(numRows)) {
            const uint32_t rowId = static_cast<uint32_t>(row);
            degree = static_cast<IdxT>(indptr[rowId + 1] - indptr[rowId]);
        }
        out[query] = degree;
    }
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetRowNnzKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ IdxT* out, uint32_t count,
    uint32_t numRows)
{
    Simt::VF_CALL<CountSimt<IdxT>>(Simt::Dim3{kCsrGetRowNnzThreads}, indptr, rows, out, count,
                                   numRows);
}

}  // namespace

namespace opsgnn {

template <typename IdxT>
void LaunchCsrGetRowNnz(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                        const IdxT* rows, IdxT* out, uint32_t count, uint32_t numRows)
{
    CsrGetRowNnzKernel<IdxT><<<blocks, nullptr, stream>>>(indptr, rows, out, count, numRows);
}

template void LaunchCsrGetRowNnz<int32_t>(uint32_t, aclrtStream, const int32_t*, const int32_t*,
                                          int32_t*, uint32_t, uint32_t);
template void LaunchCsrGetRowNnz<int64_t>(uint32_t, aclrtStream, const int64_t*, const int64_t*,
                                          int64_t*, uint32_t, uint32_t);

}  // namespace opsgnn
