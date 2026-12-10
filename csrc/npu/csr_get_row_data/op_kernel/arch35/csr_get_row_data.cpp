/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (Ascend 950) compilation unit of CSRGetRowData: a SIMT lane owns a
// contiguous stripe of the query list, so the three passes keep the output in
// `rows` order without a global atomic:
//
//   count  -- every lane writes the entry count of its rows and publishes its own
//             sum; the stripes tile [0, count) so the sums can be scanned;
//   bases  -- one lane scans the sums into per-lane output bases and the exact
//             output length, which the host reads back to size the result;
//   copy   -- every lane replays the slice of the output it owns and writes the
//             stored values, or the global edge ids when no `data` was given.
//
// A lane is a SIMT thread inside an AIV; arch22 publishes one sum per AIV
// instead, so the scan width travels in `lanes`.

#include "csr_get_row_data/op_kernel/common/csr_get_row_data_launch.h"

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ != 310
#error "arch35/csr_get_row_data.cpp must be compiled for dav-3510 (Ascend 950)"
#endif

namespace {

using namespace AscendC;

// One vector-function call always runs a full AIV thread group, so the stripe
// width per AIV is fixed at 64 lanes; the remaining threads of the group exit
// immediately instead of sharing lane ids.
constexpr uint32_t kCsrGetRowDataVfThreads = 256;
constexpr uint32_t kCsrGetRowDataThreads = opsgnn::CSR_GET_ROW_DATA_SIMT_THREADS;

// Query stripe [begin, end) of one lane. The stripes tile the query list in lane
// order, which is what makes the per-lane sums scannable.
struct LaneStripe {
    uint32_t begin = 0;
    uint32_t end = 0;
};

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
    if (thread >= kCsrGetRowDataThreads) {
        return false;
    }
    lane = Simt::GetBlockIdx() * kCsrGetRowDataThreads + thread;
    return true;
}

// Pass 1: entry count of every query plus this lane's sum. The second half of
// the `lengths` scratch receives, per query, the entries of the earlier queries
// of the same lane, so a query's absolute output base is that offset plus the
// base of its lane. Keeping the offsets next to the lengths avoids a fourth
// launch argument for a scratch array only arch35 uses.
template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetRowDataVfThreads) void CountSimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ int64_t* lengths,
    __gm__ int64_t* laneSums, uint32_t count, uint32_t numRows, uint32_t lanes)
{
    uint32_t lane = 0;
    if (!LaneOfGrid(lane)) {
        return;
    }
    const LaneStripe stripe = StripeOf(lane, lanes, count);
    __gm__ int64_t* rowOffsets = lengths + count;
    int64_t sum = 0;
    for (uint32_t i = stripe.begin; i < stripe.end; ++i) {
        const int64_t row = static_cast<int64_t>(rows[i]);
        int64_t length = 0;
        if (row >= 0 && row < static_cast<int64_t>(numRows)) {
            const uint32_t rowId = static_cast<uint32_t>(row);
            length = static_cast<int64_t>(indptr[rowId + 1]) -
                     static_cast<int64_t>(indptr[rowId]);
        }
        lengths[i] = length;
        rowOffsets[i] = sum;
        sum += length;
    }
    laneSums[lane] = sum;
}

// Pass 2: exclusive scan of the lane sums. One thread of one AIV walks the lanes
// in order, which is cheap because there are `lanes` of them, not `count`.
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetRowDataVfThreads) void BasesSimt(
    __gm__ const int64_t* laneSums, __gm__ int64_t* laneBases, __gm__ int64_t* total,
    uint32_t lanes)
{
    if (Simt::GetThreadIdx() != 0) {
        return;
    }
    int64_t running = 0;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        laneBases[lane] = running;
        running += laneSums[lane];
    }
    total[0] = running;
}

// Absolute output base of query `index`: the entries of the earlier queries of
// its own lane plus the base of that lane. It is available to every lane because
// the stripes are index-contiguous, which is what lets the copy pass ignore the
// lane boundaries of the count pass.
__simt_callee__ __aicore__ inline int64_t QueryBase(uint32_t index, uint32_t lanes,
                                                    uint32_t count,
                                                    __gm__ const int64_t* laneBases,
                                                    __gm__ const int64_t* rowOffsets)
{
    const uint64_t perLane = lanes == 0
                                 ? 0
                                 : (static_cast<uint64_t>(count) + lanes - 1) / lanes;
    const uint32_t owner =
        perLane == 0 ? 0 : static_cast<uint32_t>(static_cast<uint64_t>(index) / perLane);
    return laneBases[owner] + rowOffsets[index];
}

// First query whose output slice ends after `target`. The slices are monotone in
// the query order, so one binary search places the start of a lane's range.
__simt_callee__ __aicore__ inline uint32_t FirstQueryOf(int64_t target, uint32_t count,
                                                        uint32_t lanes,
                                                        __gm__ const int64_t* laneBases,
                                                        __gm__ const int64_t* rowOffsets,
                                                        __gm__ const int64_t* lengths)
{
    uint32_t low = 0;
    uint32_t high = count;
    while (low < high) {
        const uint32_t mid = low + (high - low) / 2;
        const int64_t stop = QueryBase(mid, lanes, count, laneBases, rowOffsets) + lengths[mid];
        if (stop <= target) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// Pass 3: copy the entries of every row into its slice of the concatenated
// output. The work is striped by output element, not by query, so one very long
// row is spread over the whole grid instead of serializing on the lane that owns
// it; a lane finds its first query by binary search, because the query slices
// are monotone in the query order. `lengths` carries the local offsets of the
// count pass in its second half.
template <typename IdxT, typename ValT>
__simt_vf__ __aicore__ LAUNCH_BOUND(kCsrGetRowDataVfThreads) void CopySimt(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ const int64_t* lengths,
    __gm__ const int64_t* laneBases, __gm__ const ValT* data, __gm__ ValT* out, uint32_t count,
    uint32_t numRows, uint32_t hasData, uint32_t outElems, uint32_t lanes)
{
    if (outElems == 0 || count == 0) {
        return;
    }
    uint32_t lane = 0;
    if (!LaneOfGrid(lane)) {
        return;
    }
    const __gm__ const int64_t* rowOffsets = lengths + count;
    const uint64_t total = outElems;
    const uint64_t perLane = (total + lanes - 1) / lanes;
    const uint64_t laneBegin = static_cast<uint64_t>(lane) * perLane;
    const uint64_t laneEnd = laneBegin + perLane;
    const int64_t myBegin = static_cast<int64_t>(laneBegin < total ? laneBegin : total);
    const int64_t myEnd = static_cast<int64_t>(laneEnd < total ? laneEnd : total);
    if (myBegin >= myEnd) {
        return;
    }
    const uint32_t first = FirstQueryOf(myBegin, count, lanes, laneBases, rowOffsets, lengths);
    for (uint32_t query = first; query < count; ++query) {
        const int64_t base = QueryBase(query, lanes, count, laneBases, rowOffsets);
        if (base >= myEnd) {
            break;
        }
        const int64_t length = lengths[query];
        if (length <= 0) {
            continue;
        }
        const int64_t row = static_cast<int64_t>(rows[query]);
        if (row < 0 || row >= static_cast<int64_t>(numRows)) {
            continue;
        }
        const int64_t source = static_cast<int64_t>(indptr[static_cast<uint32_t>(row)]);
        // The first query of a lane may start in the middle of its row.
        const int64_t first = myBegin > base ? myBegin - base : 0;
        const int64_t stop = myEnd - base < length ? myEnd - base : length;
        for (int64_t entry = first; entry < stop; ++entry) {
            out[base + entry] = hasData != 0 ? data[source + entry]
                                             : static_cast<ValT>(source + entry);
        }
    }
}

template <typename IdxT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetRowDataCountKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ int64_t* lengths,
    __gm__ int64_t* laneSums, uint32_t count, uint32_t numRows, uint32_t lanes)
{
    Simt::VF_CALL<CountSimt<IdxT>>(Simt::Dim3{kCsrGetRowDataVfThreads}, indptr, rows, lengths,
                                   laneSums, count, numRows, lanes);
}

__attribute__((aiv)) __global__ __aicore__ void CsrGetRowDataBasesKernel(
    __gm__ const int64_t* laneSums, __gm__ int64_t* laneBases, __gm__ int64_t* total,
    uint32_t lanes)
{
    Simt::VF_CALL<BasesSimt>(Simt::Dim3{kCsrGetRowDataVfThreads}, laneSums, laneBases, total, lanes);
}

template <typename IdxT, typename ValT>
__attribute__((aiv)) __global__ __aicore__ void CsrGetRowDataCopyKernel(
    __gm__ const IdxT* indptr, __gm__ const IdxT* rows, __gm__ const int64_t* lengths,
    __gm__ const int64_t* laneBases, __gm__ const ValT* data, __gm__ ValT* out, uint32_t count,
    uint32_t numRows, uint32_t hasData, uint32_t outElems, uint32_t lanes)
{
    Simt::VF_CALL<CopySimt<IdxT, ValT>>(Simt::Dim3{kCsrGetRowDataVfThreads}, indptr, rows, lengths,
                                        laneBases, data, out, count, numRows, hasData, outElems,
                                        lanes);
}

}  // namespace

namespace opsgnn {

template <typename IdxT>
void LaunchCsrGetRowDataCount(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                              const IdxT* rows, int64_t* lengths, int64_t* laneSums,
                              uint32_t count, uint32_t numRows)
{
    CsrGetRowDataCountKernel<IdxT><<<blocks, nullptr, stream>>>(
        indptr, rows, lengths, laneSums, count, numRows,
        blocks * CSR_GET_ROW_DATA_SIMT_THREADS);
}

void LaunchCsrGetRowDataBases(uint32_t blocks, aclrtStream stream, const int64_t* laneSums,
                              int64_t* laneBases, int64_t* total, uint32_t lanes)
{
    CsrGetRowDataBasesKernel<<<blocks, nullptr, stream>>>(laneSums, laneBases, total, lanes);
}

template <typename IdxT, typename ValT>
void LaunchCsrGetRowDataCopy(uint32_t blocks, aclrtStream stream, const IdxT* indptr,
                             const IdxT* rows, const int64_t* lengths,
                             const int64_t* laneBases, const void* data, void* out,
                             uint32_t count, uint32_t numRows, uint32_t hasData,
                             uint32_t outElems)
{
    CsrGetRowDataCopyKernel<IdxT, ValT><<<blocks, nullptr, stream>>>(
        indptr, rows, lengths, laneBases, static_cast<const ValT*>(data),
        static_cast<ValT*>(out), count, numRows, hasData, outElems,
        blocks * CSR_GET_ROW_DATA_SIMT_THREADS);
}

OPSGNN_CSR_GET_ROW_DATA_INSTANTIATE_ALL();

}  // namespace opsgnn
