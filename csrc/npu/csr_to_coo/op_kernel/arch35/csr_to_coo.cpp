/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) conversion of a CSR matrix to COO.
//
// The two branches mirror DGL's CSRToCOO:
//   plain     -- every edge [indptr[row], indptr[row + 1]) receives its row id;
//                col and data are returned unchanged by the Host;
//   dataAsOrder -- data[e] is the destination slot of edge e, so the row and
//                column are scattered into that slot. The Host pre-fills the row
//                array with -1 and rejects a result with any sentinel left, which
//                catches duplicate and out-of-range destinations without a
//                second validation pass.
//
// Each branch has a row-major form (one thread per row looping its edges) and an
// edge-major form (one thread per edge, finding its row by binary search) for
// matrices with a few very high-degree rows, so a single hot row cannot pin the
// work to one SIMT thread.

#include "csr_to_coo/op_kernel/arch35/csr_to_coo.h"

#include "common/aiv_launch_utils.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_to_coo.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// SIMT threads per AIV.
constexpr uint32_t kCsrToCooThreads = 256;
// Edge-major is only useful for a small row table with a very high average
// degree; the thresholds follow the ptr2ind kernel's adaptive split.
constexpr int64_t kEdgeMajorMaxRows = 4096;
constexpr int64_t kEdgeMajorMinNnz = 4096;
constexpr int64_t kEdgeMajorMinDegree = 256;

template <typename IdT>
__simt_callee__ __aicore__ inline int64_t RowOfEdge(__gm__ const IdT* indptr, int64_t numRows,
                                                    int64_t edge)
{
    int64_t lower = 0;
    int64_t upper = numRows;
    while (lower < upper) {
        const int64_t mid = lower + (upper - lower) / 2;
        if (static_cast<int64_t>(indptr[mid + 1]) <= edge) {
            lower = mid + 1;
        } else {
            upper = mid;
        }
    }
    return lower;
}

template <typename IdT, bool DataAsOrder>
__simt_callee__ __aicore__ inline void StoreEdge(__gm__ const IdT* indices,
                                                __gm__ const IdT* data, __gm__ IdT* rowOut,
                                                __gm__ IdT* colOut, int64_t row, int64_t edge,
                                                int64_t nnz)
{
    if constexpr (DataAsOrder) {
        const int64_t dest = static_cast<int64_t>(data[edge]);
        if (dest >= 0 && dest < nnz) {
            rowOut[dest] = static_cast<IdT>(row);
            colOut[dest] = indices[edge];
        }
    } else {
        rowOut[edge] = static_cast<IdT>(row);
    }
}

template <typename IdT, bool EdgeMajor, bool DataAsOrder>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrToCooThreads) void CsrToCooSimt(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ const IdT* data,
    __gm__ IdT* rowOut, __gm__ IdT* colOut, int64_t numRows, int64_t nnz)
{
    const int64_t threads = Simt::GetThreadNum();
    const int64_t stride = static_cast<int64_t>(Simt::GetBlockNum()) * threads;
    const int64_t start =
        static_cast<int64_t>(Simt::GetBlockIdx()) * threads + Simt::GetThreadIdx();
    if constexpr (EdgeMajor) {
        for (int64_t edge = start; edge < nnz; edge += stride) {
            const int64_t row = RowOfEdge(indptr, numRows, edge);
            if (row < numRows) {
                StoreEdge<IdT, DataAsOrder>(indices, data, rowOut, colOut, row, edge, nnz);
            }
        }
        return;
    }
    for (int64_t row = start; row < numRows; row += stride) {
        int64_t begin = static_cast<int64_t>(indptr[row]);
        int64_t end = static_cast<int64_t>(indptr[row + 1]);
        if (begin < 0) {
            begin = 0;
        }
        if (end > nnz) {
            end = nnz;
        }
        for (int64_t edge = begin; edge < end; ++edge) {
            StoreEdge<IdT, DataAsOrder>(indices, data, rowOut, colOut, row, edge, nnz);
        }
    }
}

template <typename IdT, bool EdgeMajor, bool DataAsOrder>
__attribute__((aiv)) __global__ __aicore__ void CsrToCooKernel(
    __gm__ const IdT* indptr, __gm__ const IdT* indices, __gm__ const IdT* data,
    __gm__ IdT* rowOut, __gm__ IdT* colOut, int64_t numRows, int64_t nnz)
{
    Simt::VF_CALL<CsrToCooSimt<IdT, EdgeMajor, DataAsOrder>>(
        Simt::Dim3{kCsrToCooThreads}, indptr, indices, data, rowOut, colOut, numRows, nnz);
}

bool UseEdgeMajor(int64_t numRows, int64_t nnz)
{
    return numRows > 0 && numRows <= kEdgeMajorMaxRows && nnz >= kEdgeMajorMinNnz &&
           nnz / numRows >= kEdgeMajorMinDegree;
}

uint32_t BlocksFor(int64_t workItems)
{
    const uint64_t wanted =
        (static_cast<uint64_t>(workItems) + kCsrToCooThreads - 1) / kCsrToCooThreads;
    const uint32_t need =
        wanted > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(wanted);
    return ops_gnn::sparse::ResolveAivCoreNum(need);
}

}  // namespace

namespace opsgnn {

template <typename IdT>
void LaunchCsrToCoo(aclrtStream stream, const IdT* indptr, IdT* row, int64_t numRows,
                    int64_t nnz)
{
    if (numRows <= 0 || nnz <= 0) {
        return;
    }
    const bool edgeMajor = UseEdgeMajor(numRows, nnz);
    const uint32_t blocks = BlocksFor(edgeMajor ? nnz : numRows);
    if (edgeMajor) {
        CsrToCooKernel<IdT, true, false><<<blocks, nullptr, stream>>>(
            indptr, nullptr, nullptr, row, nullptr, numRows, nnz);
    } else {
        CsrToCooKernel<IdT, false, false><<<blocks, nullptr, stream>>>(
            indptr, nullptr, nullptr, row, nullptr, numRows, nnz);
    }
}

template <typename IdT>
void LaunchCsrToCooDataAsOrder(aclrtStream stream, const IdT* indptr, const IdT* indices,
                               const IdT* data, IdT* row, IdT* col, int64_t numRows, int64_t nnz)
{
    if (numRows <= 0 || nnz <= 0) {
        return;
    }
    const bool edgeMajor = UseEdgeMajor(numRows, nnz);
    const uint32_t blocks = BlocksFor(edgeMajor ? nnz : numRows);
    if (edgeMajor) {
        CsrToCooKernel<IdT, true, true><<<blocks, nullptr, stream>>>(
            indptr, indices, data, row, col, numRows, nnz);
    } else {
        CsrToCooKernel<IdT, false, true><<<blocks, nullptr, stream>>>(
            indptr, indices, data, row, col, numRows, nnz);
    }
}

template void LaunchCsrToCoo<int32_t>(aclrtStream, const int32_t*, int32_t*, int64_t, int64_t);
template void LaunchCsrToCoo<int64_t>(aclrtStream, const int64_t*, int64_t*, int64_t, int64_t);
template void LaunchCsrToCooDataAsOrder<int32_t>(aclrtStream, const int32_t*, const int32_t*,
                                                 const int32_t*, int32_t*, int32_t*, int64_t,
                                                 int64_t);
template void LaunchCsrToCooDataAsOrder<int64_t>(aclrtStream, const int64_t*, const int64_t*,
                                                 const int64_t*, int64_t*, int64_t*, int64_t,
                                                 int64_t);

}  // namespace opsgnn
