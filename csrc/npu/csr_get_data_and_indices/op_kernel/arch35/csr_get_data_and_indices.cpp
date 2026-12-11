/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRGetDataAndIndices: a SIMT lane owns
// a contiguous stripe of the query list, so the three passes keep the output in
// `rows` order without a global atomic:
//
//   count  -- every lane counts the matching entries of its queries and
//             publishes its own match sum; the stripes tile [0, count) so the
//             sums can be scanned;
//   bases  -- one lane scans the sums into per-lane output bases and the exact
//             output length, which the host reads back to size both results;
//   copy   -- every lane walks its own queries again and writes the edge id and
//             the stored value, or the edge id alone when no `data` was given.
//
// A lane is a SIMT thread inside an AIV; arch22 publishes one sum per AIV
// instead, so the scan width travels in `lanes`.

#include "csr_get_data_and_indices/op_kernel/common/csr_get_data_and_indices_launch.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_get_data_and_indices.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// One vector-function call runs a full AIV thread group of 256 threads, and all
// of them own a lane, so the query stripes use the whole group.
constexpr uint32_t kCsrGetDataAndIndicesVfThreads = 256;
constexpr uint32_t kCsrGetDataAndIndicesThreads = opsgnn::CSR_GET_DATA_AND_INDICES_SIMT_THREADS;

// Query stripe [begin, end) of one lane. The stripes tile the query list in lane
// order, which is what makes the per-lane sums scannable.
struct LaneStripe {
    uint32_t begin = 0;
    uint32_t end = 0;
};

// Lanes of the grid. The lane ids are contiguous over the blocks, so the stripes
// they derive tile the query list exactly.
__simt_callee__ __aicore__ inline uint32_t LanesOfGrid()
{
    return static_cast<uint32_t>(Simt::GetBlockNum()) * kCsrGetDataAndIndicesThreads;
}

__simt_callee__ __aicore__ inline LaneStripe StripeOf(uint32_t lane, uint32_t lanes,
                                                      uint32_t count)
{
    LaneStripe stripe;
    if (lanes == 0) {
        // No lane of the grid can own work; the whole query list stays unassigned.
        stripe.begin = count;
        stripe.end = count;
        return stripe;
    }
    const uint64_t perLane = (static_cast<uint64_t>(count) + lanes - 1) / lanes;
    const uint64_t laneBegin = static_cast<uint64_t>(lane) * perLane;
    stripe.begin = laneBegin < count ? static_cast<uint32_t>(laneBegin) : count;
    const uint64_t laneEnd = laneBegin + perLane;
    stripe.end = laneEnd < count ? static_cast<uint32_t>(laneEnd) : count;
    return stripe;
}

// Whether this thread owns a lane, and which lane it is. The lane ids stay
// contiguous over the grid, which the query stripes and the scan rely on.
__simt_callee__ __aicore__ inline bool LaneOfGrid(uint32_t& lane)
{
    const uint32_t thread = Simt::GetThreadIdx();
    if (thread >= kCsrGetDataAndIndicesThreads) {
        return false;
    }
    lane = Simt::GetBlockIdx() * kCsrGetDataAndIndicesThreads + thread;
    return true;
}

// Pass 1: match count of every query plus this lane's sum. The second half of
// the `lengths` scratch receives, per query, the matches of the earlier queries
// of the same lane, so a query's absolute output base is that offset plus the
// base of its lane. Keeping the offsets next to the lengths avoids a fourth
// launch argument for a scratch array only arch35 uses.
template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetDataAndIndicesVfThreads) void CountSimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ int64_t* lengths, __gm__ int64_t* laneSums, uint32_t count,
    uint32_t numRows, uint32_t rowStride, uint32_t colStride)
{
    uint32_t lane = 0;
    if (!LaneOfGrid(lane)) {
        return;
    }
    const LaneStripe stripe = StripeOf(lane, LanesOfGrid(), count);
    __gm__ int64_t* queryOffsets = lengths + count;
    int64_t sum = 0;
    for (uint32_t i = stripe.begin; i < stripe.end; ++i) {
        int64_t matched = 0;
        const int64_t row = static_cast<int64_t>(rows[i * rowStride]);
        if (row >= 0 && row < static_cast<int64_t>(numRows)) {
            const uint32_t rowId = static_cast<uint32_t>(row);
            const IdxT col = cols[i * colStride];
            const int64_t begin = static_cast<int64_t>(indptr[rowId]);
            const int64_t end = static_cast<int64_t>(indptr[rowId + 1]);
            for (int64_t entry = begin; entry < end; ++entry) {
                if (indices[entry] == col) {
                    ++matched;
                }
            }
        }
        lengths[i] = matched;
        queryOffsets[i] = sum;
        sum += matched;
    }
    laneSums[lane] = sum;
}

// Pass 2: exclusive scan of the lane sums. One thread of one AIV walks the lanes
// in order, which is cheap because there are `lanes` of them, not `count`.
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetDataAndIndicesVfThreads) void BasesSimt(
    __gm__ const int64_t* laneSums, __gm__ int64_t* laneBases, __gm__ int64_t* total,
    uint32_t lanes)
{
    // One lane of one AIV owns the scan: the bases must be written in lane order,
    // and a second block would rewrite the same slots while the first one walks.
    if (Simt::GetBlockIdx() != 0 || Simt::GetThreadIdx() != 0) {
        return;
    }
    int64_t running = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        laneBases[lane] = running;
        running += laneSums[lane];
    }
    total[0] = running;
}

// One query: write its matching entries starting at `base`. The row range is
// scanned once in storage order, so the k-th match of the query lands at base + k.
template <typename IdxT, typename ValT>
__simt_callee__ __aicore__ inline void CopyQuery(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ const ValT* data, __gm__ IdxT* outEdge,
    __gm__ ValT* outValue, uint32_t numRows, uint32_t rowStride, uint32_t colStride,
    uint32_t hasData, uint32_t query, int64_t base, int64_t length)
{
    const int64_t row = static_cast<int64_t>(rows[query * rowStride]);
    if (row < 0 || row >= static_cast<int64_t>(numRows)) {
        return;
    }
    const uint32_t rowId = static_cast<uint32_t>(row);
    const IdxT col = cols[query * colStride];
    const int64_t begin = static_cast<int64_t>(indptr[rowId]);
    const int64_t end = static_cast<int64_t>(indptr[rowId + 1]);
    int64_t k = 0;
    for (int64_t entry = begin; entry < end && k < length; ++entry) {
        if (indices[entry] != col) {
            continue;
        }
        const int64_t position = base + k;
        outEdge[position] = static_cast<IdxT>(entry);
        outValue[position] = hasData != 0 ? data[entry] : static_cast<ValT>(entry);
        ++k;
    }
}

// Pass 3: copy the matching entries of every query into its slice of the two
// outputs. The lanes own the same query stripes as the count pass, so every row is
// scanned exactly once and the k-th match of a query lands at its base + k.
template <typename IdxT, typename ValT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetDataAndIndicesVfThreads) void CopySimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ const int64_t* lengths, __gm__ const int64_t* laneBases,
    __gm__ const ValT* data, __gm__ IdxT* outEdge, __gm__ ValT* outValue, uint32_t count,
    uint32_t numRows, uint32_t rowStride, uint32_t colStride, uint32_t hasData,
    uint32_t outElems)
{
    if (outElems == 0 || count == 0) {
        return;
    }
    uint32_t lane = 0;
    if (!LaneOfGrid(lane)) {
        return;
    }
    const LaneStripe stripe = StripeOf(lane, LanesOfGrid(), count);
    if (stripe.begin >= stripe.end) {
        return;
    }
    const __gm__ const int64_t* queryOffsets = lengths + count;
    const int64_t laneBase = laneBases[lane];
    for (uint32_t query = stripe.begin; query < stripe.end; ++query) {
        if (lengths[query] <= 0) {
            continue;
        }
        CopyQuery(indptr, indices, rows, cols, data, outEdge, outValue, numRows, rowStride,
                  colStride, hasData, query, laneBase + queryOffsets[query], lengths[query]);
    }
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetDataAndIndicesCountKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ int64_t* lengths, __gm__ int64_t* laneSums, uint32_t count,
    uint32_t numRows, uint32_t rowStride, uint32_t colStride)
{
    Simt::VF_CALL<CountSimt<IdxT>>(Simt::Dim3{kCsrGetDataAndIndicesVfThreads}, indptr, indices,
                                   rows, cols, lengths, laneSums, count, numRows, rowStride,
                                   colStride);
}

__attribute__((aiv)) __global__ __aicore__ void CsrGetDataAndIndicesBasesKernel(
    __gm__ const int64_t* laneSums, __gm__ int64_t* laneBases, __gm__ int64_t* total,
    uint32_t lanes)
{
    Simt::VF_CALL<BasesSimt>(Simt::Dim3{kCsrGetDataAndIndicesVfThreads}, laneSums, laneBases,
                             total, lanes);
}

template <typename IdxT, typename ValT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetDataAndIndicesCopyKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* indices, __gm__ const IdxT* rows,
    __gm__ const IdxT* cols, __gm__ const int64_t* lengths, __gm__ const int64_t* laneBases,
    __gm__ const ValT* data, __gm__ IdxT* outEdge, __gm__ ValT* outValue, uint32_t count,
    uint32_t numRows, uint32_t rowStride, uint32_t colStride, uint32_t hasData,
    uint32_t outElems)
{
    Simt::VF_CALL<CopySimt<IdxT, ValT>>(Simt::Dim3{kCsrGetDataAndIndicesVfThreads}, indptr,
                                        indices, rows, cols, lengths, laneBases, data, outEdge,
                                        outValue, count, numRows, rowStride, colStride, hasData,
                                        outElems);
}

}  // namespace

namespace opsgnn {

template <typename IdxT>
void LaunchCsrGetDataAndIndicesCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                     const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                     int64_t* lengths, int64_t* laneSums, uint32_t count,
                                     uint32_t numRows, uint32_t rowStride, uint32_t colStride)
{
    CsrGetDataAndIndicesCountKernel<IdxT><<<blocks, nullptr, stream>>>(
        indptr, indices, rows, cols, lengths, laneSums, count, numRows, rowStride, colStride);
}

void LaunchCsrGetDataAndIndicesBases(uint32_t blocks, aclrtStream stream,
                                     const int64_t* laneSums, int64_t* laneBases,
                                     int64_t* total, uint32_t lanes)
{
    CsrGetDataAndIndicesBasesKernel<<<blocks, nullptr, stream>>>(laneSums, laneBases, total,
                                                                 lanes);
}

template <typename IdxT, typename ValT>
void LaunchCsrGetDataAndIndicesCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                                    const IdxT* indices, const IdxT* rows, const IdxT* cols,
                                    const int64_t* lengths, const int64_t* laneBases,
                                    const void* data, void* outEdge, void* outData,
                                    uint32_t count, uint32_t numRows, uint32_t rowStride,
                                    uint32_t colStride, uint32_t hasData, uint32_t outElems)
{
    CsrGetDataAndIndicesCopyKernel<IdxT, ValT><<<blocks, nullptr, stream>>>(
        indptr, indices, rows, cols, lengths, laneBases, static_cast<const ValT*>(data),
        static_cast<IdxT*>(outEdge), static_cast<ValT*>(outData), count, numRows, rowStride,
        colStride, hasData, outElems);
}

OPSGNN_CSR_GET_DATA_AND_INDICES_INSTANTIATE_ALL();

}  // namespace opsgnn
