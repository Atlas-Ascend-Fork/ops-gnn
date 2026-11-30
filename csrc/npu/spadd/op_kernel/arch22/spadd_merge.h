/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Ordered two-way merge of the arch22 spadd kernels. The shared helpers (UB
// tiles, grouping and bounds) live in ``spadd_kernel.h``, which includes this
// header after them; keeping the two device headers separate holds each file
// below the 500-line file limit.
#pragma once
#include "../common/spadd_common.h"
#include "../common/spadd_device.h"

namespace opsgnn {
namespace spadd_a2 {

// Number of unique columns of one output row: both operand rows are sorted, so
// the shared union walk over their columns is enough.
__aicore__ inline int32_t CountOneRow(const AscendC::GlobalTensor<int32_t>& rowPtrA,
                                      __gm__ const int32_t* colIndA,
                                      const AscendC::GlobalTensor<int32_t>& rowPtrB,
                                      __gm__ const int32_t* colIndB, int64_t row)
{
    const uint64_t at = static_cast<uint64_t>(row);
    return SpaddUnionCount(colIndA, rowPtrA.GetValue(at), rowPtrA.GetValue(at + 1), colIndB,
                           rowPtrB.GetValue(at), rowPtrB.GetValue(at + 1), kMaxCol);
}

// Unique coordinates of every output row. Each block owns eight whole groups of
// ``counts``, so its writes never share a 32-byte block with another AIV.
__aicore__ inline void CountRows(const AscendC::GlobalTensor<int32_t>& rowPtrA,
                                 __gm__ const int32_t* colIndA,
                                 const AscendC::GlobalTensor<int32_t>& rowPtrB,
                                 __gm__ const int32_t* colIndB,
                                 const AscendC::GlobalTensor<int32_t>& counts, int64_t begin,
                                 int64_t end, const AscendC::LocalTensor<int32_t>& tile)
{
    uint32_t inGroup = 0;
    int64_t groupStart = begin;
    for (int64_t row = begin; row < end; ++row) {
        tile.SetValue(inGroup, CountOneRow(rowPtrA, colIndA, rowPtrB, colIndB, row));
        ++inGroup;
        if (inGroup < static_cast<uint32_t>(kInt32Group)) {
            continue;
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(counts[groupStart], tile, BytesParams<int32_t>(inGroup));
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_MTE2>();
        groupStart = row + 1;
        inGroup = 0;
    }
    if (inGroup > 0) {
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(counts[groupStart], tile, BytesParams<int32_t>(inGroup));
        Sync<AscendC::HardEvent::MTE3_S>();
    }
}

// First row whose output ends after ``position``; ``rowPtr`` is the exclusive
// prefix sum of the unique counts, so it is non-decreasing.
__aicore__ inline int64_t FindRow(const AscendC::GlobalTensor<int32_t>& rowPtr, int64_t rows,
                                  int64_t position)
{
    int64_t low = 0;
    int64_t high = rows;
    while (low < high) {
        const int64_t mid = low + (high - low) / 2;
        if (rowPtr.GetValue(static_cast<uint64_t>(mid) + 1) <= position) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// Store a staged group of outputs. The three arrays are written as one range of
// whole 32-byte blocks, and ``dst`` is the first output of the range.
template <typename T>
__aicore__ inline void FlushOutputs(const AscendC::GlobalTensor<int64_t>& indexC,
                                    const AscendC::GlobalTensor<T>& valueC, int64_t total,
                                    int64_t dst, uint32_t count,
                                    const AscendC::LocalTensor<int64_t>& rowTile,
                                    const AscendC::LocalTensor<int64_t>& colTile,
                                    const AscendC::LocalTensor<T>& valTile)
{
    Sync<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyPad(indexC[dst], rowTile, BytesParams<int64_t>(count));
    AscendC::DataCopyPad(indexC[total + dst], colTile, BytesParams<int64_t>(count));
    AscendC::DataCopyPad(valueC[dst], valTile, BytesParams<T>(count));
    Sync<AscendC::HardEvent::MTE3_S>();
}

// Value of the next coordinate of the union of one row pair. ``i``/``j`` are the
// cursors of the two rows and the coordinate that is emitted consumes its
// cursor; ``alpha`` scales the right operand, and a coordinate present on both
// sides accumulates both weights.
template <typename T>
__aicore__ inline float NextValue(int32_t& i, int32_t iEnd, int32_t& j, int32_t jEnd, int32_t& col,
                                  const AscendC::GlobalTensor<int32_t>& colIndA,
                                  const AscendC::GlobalTensor<T>& valA,
                                  const AscendC::GlobalTensor<int32_t>& colIndB,
                                  const AscendC::GlobalTensor<T>& valB, float alpha)
{
    const int32_t aCol = i < iEnd ? colIndA.GetValue(static_cast<uint64_t>(i)) : kMaxCol;
    const int32_t bCol = j < jEnd ? colIndB.GetValue(static_cast<uint64_t>(j)) : kMaxCol;
    if (aCol > bCol) {
        col = bCol;
        const float right = ToFloat(valB.GetValue(static_cast<uint64_t>(j)));
        ++j;
        return alpha * right;
    }
    col = aCol;
    float value = ToFloat(valA.GetValue(static_cast<uint64_t>(i)));
    ++i;
    if (aCol == bCol) {
        value += alpha * ToFloat(valB.GetValue(static_cast<uint64_t>(j)));
        ++j;
    }
    return value;
}

// Merge the output range [begin, end) of the coalesced result. Each block owns
// whole groups of the output arrays; a binary search places the first output and
// the merge then walks the rows that intersect the range. The first row of a
// range may start before ``begin``, so its leading outputs are consumed without
// being written.
template <typename T>
__aicore__ inline void MergeRange(const AscendC::GlobalTensor<int32_t>& rowPtrA,
                                  const AscendC::GlobalTensor<int32_t>& colIndA,
                                  const AscendC::GlobalTensor<T>& valA,
                                  const AscendC::GlobalTensor<int32_t>& rowPtrB,
                                  const AscendC::GlobalTensor<int32_t>& colIndB,
                                  const AscendC::GlobalTensor<T>& valB,
                                  const AscendC::GlobalTensor<int32_t>& rowPtrOut,
                                  const AscendC::GlobalTensor<int64_t>& indexC,
                                  const AscendC::GlobalTensor<T>& valueC, int32_t rows,
                                  int32_t total, float alpha, int64_t begin, int64_t end,
                                  const AscendC::LocalTensor<int64_t>& rowTile,
                                  const AscendC::LocalTensor<int64_t>& colTile,
                                  const AscendC::LocalTensor<T>& valTile)
{
    if (begin >= end) {
        return;
    }
    int64_t row = FindRow(rowPtrOut, rows, begin);
    int64_t skip = begin - rowPtrOut.GetValue(static_cast<uint64_t>(row));
    int64_t written = begin;
    uint32_t staged = 0;
    for (; row < rows && written < end; ++row) {
        int32_t i = rowPtrA.GetValue(static_cast<uint64_t>(row));
        const int32_t iEnd = rowPtrA.GetValue(static_cast<uint64_t>(row) + 1);
        int32_t j = rowPtrB.GetValue(static_cast<uint64_t>(row));
        const int32_t jEnd = rowPtrB.GetValue(static_cast<uint64_t>(row) + 1);
        while (i < iEnd || j < jEnd) {
            int32_t col = 0;
            const float value =
                NextValue<T>(i, iEnd, j, jEnd, col, colIndA, valA, colIndB, valB, alpha);
            if (skip > 0) {
                --skip;
                continue;
            }
            rowTile.SetValue(staged, row);
            colTile.SetValue(staged, static_cast<int64_t>(col));
            valTile.SetValue(staged, FromFloat<T>(value));
            ++staged;
            ++written;
            if (staged == static_cast<uint32_t>(kOutputGroup)) {
                FlushOutputs(indexC, valueC, total, written - staged, staged, rowTile, colTile,
                             valTile);
                staged = 0;
            }
            if (written >= end) {
                break;
            }
        }
        skip = 0;
    }
    if (staged > 0) {
        FlushOutputs(indexC, valueC, total, written - staged, staged, rowTile, colTile, valTile);
    }
}

}  // namespace spadd_a2
}  // namespace opsgnn
