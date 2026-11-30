/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// A2/A3 (arch22) implementation of spadd.
//
// dav-2201 has no SIMT execution, so the operator runs as classic AscendC
// kernels:
//
//   1. narrow the int64 COO indices to int32 and validate them,
//   2. build the CSR row pointers of both operands (the row ids are sorted, so a
//      binary search plus one linear walk replaces a histogram and a scan),
//   3. count the unique coordinates of every output row with an ordered two-way
//      merge of the two operand rows,
//   4. prefix sum those counts into the output row pointers,
//   5. merge both operands again and write the coalesced COO result.
//
// Every global-memory write leaves through ``DataCopyPad``. A scalar store on
// this hardware rewrites the whole 32-byte block that holds the value, which is
// why these kernels never store to global memory that way; ``DataCopyPad``
// writes exactly the bytes it is given, so neighbouring elements of one block may
// be written by different AIVs. The parallel passes below still partition their
// outputs on whole 32-byte blocks, which keeps every range aligned.
#pragma once
#include <cstdint>

#include "kernel_operator.h"

#include "../common/spadd_common.h"
#include "../common/spadd_device.h"

namespace opsgnn {
namespace spadd_a2 {

// Elements moved per transfer, and per-row buffers of the row-parallel phases.
constexpr int64_t kEdgeTile = 2048;
constexpr int64_t kRowTile = 1024;
constexpr int64_t kScanTile = 2048;

// Elements of one 32-byte global block. The parallel passes partition their rows
// or edges on these boundaries, so no block is shared by two AIVs.
constexpr int64_t kInt32Group = 8;

// One staged output occupies an int64 row, an int64 column and one value. A
// group of 16 outputs is at least 32 bytes wide for every supported dtype, and
// the output partitions start on these boundaries.
constexpr int64_t kOutputGroup = 16;

constexpr int32_t kMaxCol = 0x7FFFFFFF;

__aicore__ inline int64_t MinInt64(int64_t left, int64_t right)
{
    return left < right ? left : right;
}

__aicore__ inline uint32_t MinUint32(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

// Balanced split of ``total`` items over ``count`` workers.
__aicore__ inline int64_t Partition(int64_t total, uint32_t index, uint32_t count)
{
    if (count == 0) {
        return 0;
    }
    return static_cast<int64_t>(static_cast<uint64_t>(total) * index / count);
}

// Split boundary rounded up to ``Align`` items. Every worker derives its range
// from the same function, so the ranges tile the interval without gaps. The
// group widths are the 32-byte block widths below, so ``Align`` is a positive
// power of two and rounding up is a bit mask instead of a division.
template <int64_t Align>
__aicore__ inline int64_t AlignedBoundary(int64_t total, uint32_t index, uint32_t count)
{
    static_assert(Align > 0 && (Align & (Align - 1)) == 0,
                  "the group width must be a positive power of two");
    if (index == 0) {
        return 0;
    }
    if (index >= count) {
        return total;
    }
    const int64_t raw = Partition(total, index, count);
    const int64_t aligned = (raw + Align - 1) & ~(Align - 1);
    return aligned < total ? aligned : total;
}

__aicore__ inline uint32_t LaunchBlocks()
{
    const uint32_t block = AscendC::GetBlockNum();
    return block == 0 ? 1 : block;
}

template <AscendC::HardEvent Event>
__aicore__ inline void Sync()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline AscendC::DataCopyExtParams BytesParams(int64_t elements)
{
    return AscendC::DataCopyExtParams{
        1, static_cast<uint32_t>(elements * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
}

template <typename T>
__aicore__ inline AscendC::DataCopyPadExtParams<T> LoadParams()
{
    return AscendC::DataCopyPadExtParams<T>{false, 0, 0, 0};
}

template <typename T>
__aicore__ inline float ToFloat(T value)
{
    return static_cast<float>(value);
}

template <typename T>
__aicore__ inline T FromFloat(float value)
{
    return static_cast<T>(value);
}

// Raise the sticky status block. The block is 32 bytes and starts at word 0, so
// the atomic update never straddles a block and concurrent AIVs accumulate
// instead of overwriting each other.
__aicore__ inline void RaiseError(const AscendC::GlobalTensor<int32_t>& status,
                                  const AscendC::LocalTensor<int32_t>& flag)
{
    for (int64_t i = 0; i < SPADD_ERROR_WORDS; ++i) {
        flag.SetValue(static_cast<uint32_t>(i),
                      i == SPADD_ERROR_FLAG_WORD ? 1 : 0);
    }
    Sync<AscendC::HardEvent::S_MTE3>();
    AscendC::SetAtomicAdd<int32_t>();
    AscendC::DataCopyPad(status, flag, BytesParams<int32_t>(SPADD_ERROR_WORDS));
    Sync<AscendC::HardEvent::MTE3_S>();
    AscendC::SetAtomicNone();
}

// First index of the sorted ``keys`` array whose value is at least ``target``.
// The row ids are int64 and the narrowed columns int32, so the key type follows
// the array it searches.
template <typename Key>
__aicore__ inline int64_t LowerBound(const AscendC::GlobalTensor<Key>& keys, int64_t count,
                                     Key target)
{
    int64_t low = 0;
    int64_t high = count;
    while (low < high) {
        const int64_t mid = low + (high - low) / 2;
        if (keys.GetValue(static_cast<uint64_t>(mid)) < target) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return low;
}

// Narrow one int64 COO side to int32, reject a coordinate outside its matrix and
// a row id that is not ascending, and replace a rejected coordinate with (0, 0)
// so the following passes stay inside their buffers. ``begin`` and ``end`` are
// 32-byte groups of edges, so each output array is written by one AIV per block.
__aicore__ inline bool ConvertSide(const AscendC::GlobalTensor<int64_t>& rowIn,
                                   const AscendC::GlobalTensor<int64_t>& colIn,
                                   const AscendC::GlobalTensor<int32_t>& rowOut,
                                   const AscendC::GlobalTensor<int32_t>& colOut, int32_t rowLimit,
                                   int32_t colLimit, int64_t begin, int64_t end,
                                   const AscendC::LocalTensor<int64_t>& rowTile,
                                   const AscendC::LocalTensor<int64_t>& colTile,
                                   const AscendC::LocalTensor<int32_t>& rowOutTile,
                                   const AscendC::LocalTensor<int32_t>& colOutTile)
{
    bool failed = false;
    int64_t previous = begin > 0 ? rowIn.GetValue(static_cast<uint64_t>(begin - 1)) : -1;
    for (int64_t offset = begin; offset < end; offset += kEdgeTile) {
        const uint32_t count = static_cast<uint32_t>(MinInt64(end - offset, kEdgeTile));
        AscendC::DataCopyPad(rowTile, rowIn[offset], BytesParams<int64_t>(count),
                             LoadParams<int64_t>());
        AscendC::DataCopyPad(colTile, colIn[offset], BytesParams<int64_t>(count),
                             LoadParams<int64_t>());
        Sync<AscendC::HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < count; ++i) {
            const int64_t row = rowTile.GetValue(i);
            const int64_t col = colTile.GetValue(i);
            const bool badRow = row < 0 || row >= rowLimit;
            const bool badCol = col < 0 || col >= colLimit;
            failed = failed || badRow || badCol || row < previous;
            previous = row;
            rowOutTile.SetValue(i, badRow ? 0 : static_cast<int32_t>(row));
            colOutTile.SetValue(i, badCol ? 0 : static_cast<int32_t>(col));
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(rowOut[offset], rowOutTile, BytesParams<int32_t>(count));
        AscendC::DataCopyPad(colOut[offset], colOutTile, BytesParams<int32_t>(count));
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_MTE2>();
    }
    return failed;
}

// CSR row pointers of one narrowed side. The rows are already sorted, so a
// binary search finds the first edge of the block and one linear walk fills the
// owned rows and checks that the columns ascend strictly inside each row. A
// block writes the pointers of ``[begin, end)``; the closing pointer belongs to
// the last block, so no two AIVs meet in one 32-byte block.
__aicore__ inline bool BuildRowPtr(const AscendC::GlobalTensor<int32_t>& rows,
                                   const AscendC::GlobalTensor<int32_t>& colInd,
                                   const AscendC::GlobalTensor<int32_t>& rowPtr, int32_t edges,
                                   int32_t rowsTotal, int64_t begin, int64_t end,
                                   const AscendC::LocalTensor<int32_t>& tile)
{
    bool failed = false;
    int64_t cursor = LowerBound(rows, edges, static_cast<int32_t>(begin));
    for (int64_t base = begin; base < end; base += kRowTile) {
        const uint32_t width = static_cast<uint32_t>(MinInt64(end - base, kRowTile));
        for (uint32_t i = 0; i < width; ++i) {
            const int64_t row = base + static_cast<int64_t>(i);
            tile.SetValue(i, static_cast<int32_t>(cursor));
            int32_t previous = -1;
            while (cursor < edges && rows.GetValue(static_cast<uint64_t>(cursor)) == row) {
                const int32_t col = colInd.GetValue(static_cast<uint64_t>(cursor));
                failed = failed || col <= previous;
                previous = col;
                ++cursor;
            }
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(rowPtr[base], tile, BytesParams<int32_t>(width));
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_MTE2>();
    }
    if (end == rowsTotal) {
        tile.SetValue(0, static_cast<int32_t>(cursor));
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(rowPtr[end], tile, BytesParams<int32_t>(1));
        Sync<AscendC::HardEvent::MTE3_S>();
    }
    return failed;
}

// Exclusive prefix sum of the block's chunks, written into ``offsets`` and
// closed by the chunk total in ``chunkSums``. Each total occupies one 32-byte
// block, so AIVs that own neighbouring chunks never write into the same block.
__aicore__ inline void ScanLocal(const AscendC::GlobalTensor<int32_t>& counts,
                                 const AscendC::GlobalTensor<int32_t>& offsets,
                                 const AscendC::GlobalTensor<int32_t>& chunkSums, int32_t count,
                                 int32_t numChunks, const AscendC::LocalTensor<int32_t>& countTile,
                                 const AscendC::LocalTensor<int32_t>& offTile)
{
    const uint32_t blocks = LaunchBlocks();
    const int64_t c0 = Partition(numChunks, AscendC::GetBlockIdx(), blocks);
    const int64_t c1 = Partition(numChunks, AscendC::GetBlockIdx() + 1, blocks);
    for (int64_t chunk = c0; chunk < c1; ++chunk) {
        const int64_t chunkEnd = MinInt64(chunk * SPADD_SCAN_CHUNK + SPADD_SCAN_CHUNK, count);
        int32_t running = 0;
        for (int64_t offset = chunk * SPADD_SCAN_CHUNK; offset < chunkEnd; offset += kScanTile) {
            const uint32_t width = static_cast<uint32_t>(MinInt64(chunkEnd - offset, kScanTile));
            AscendC::DataCopyPad(countTile, counts[offset], BytesParams<int32_t>(width),
                                 LoadParams<int32_t>());
            Sync<AscendC::HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < width; ++i) {
                offTile.SetValue(i, running);
                running += countTile.GetValue(i);
            }
            Sync<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopyPad(offsets[offset], offTile, BytesParams<int32_t>(width));
            Sync<AscendC::HardEvent::MTE3_S>();
            Sync<AscendC::HardEvent::S_MTE2>();
        }
        offTile.SetValue(0, running);
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(chunkSums[chunk * SPADD_CHUNK_SUM_STRIDE_INT32], offTile,
                             BytesParams<int32_t>(1));
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_MTE2>();
    }
}

// Prefix sum of the chunk totals, plus the closing scan boundary. One block owns
// the whole pass, so the closing write in ``offsets`` has no neighbour.
__aicore__ inline void ScanChunks(const AscendC::GlobalTensor<int32_t>& chunkSums,
                                  const AscendC::GlobalTensor<int32_t>& chunkPrefix,
                                  const AscendC::GlobalTensor<int32_t>& offsets, int32_t count,
                                  int32_t numChunks, const AscendC::LocalTensor<int32_t>& prefixTile)
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    int32_t running = 0;
    for (int32_t base = 0; base < numChunks; base += kScanTile) {
        const uint32_t width =
            MinUint32(static_cast<uint32_t>(kScanTile), static_cast<uint32_t>(numChunks - base));
        for (uint32_t i = 0; i < width; ++i) {
            prefixTile.SetValue(i, running);
            running += chunkSums.GetValue(static_cast<uint64_t>(base + static_cast<int32_t>(i)) *
                                          SPADD_CHUNK_SUM_STRIDE_INT32);
        }
        Sync<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopyPad(chunkPrefix[base], prefixTile, BytesParams<int32_t>(width));
        Sync<AscendC::HardEvent::MTE3_S>();
        Sync<AscendC::HardEvent::S_MTE2>();
    }
    prefixTile.SetValue(0, running);
    Sync<AscendC::HardEvent::S_MTE3>();
    AscendC::DataCopyPad(offsets[count], prefixTile, BytesParams<int32_t>(1));
    Sync<AscendC::HardEvent::MTE3_S>();
}

// Add the per-chunk base to every chunk of the block.
__aicore__ inline void ScanAdd(const AscendC::GlobalTensor<int32_t>& offsets,
                               const AscendC::GlobalTensor<int32_t>& chunkPrefix, int32_t count,
                               int32_t numChunks, const AscendC::LocalTensor<int32_t>& offTile)
{
    const uint32_t blocks = LaunchBlocks();
    const int64_t c0 = Partition(numChunks, AscendC::GetBlockIdx(), blocks);
    const int64_t c1 = Partition(numChunks, AscendC::GetBlockIdx() + 1, blocks);
    for (int64_t chunk = c0; chunk < c1; ++chunk) {
        const int32_t base = chunkPrefix.GetValue(static_cast<uint64_t>(chunk));
        const int64_t chunkEnd = MinInt64(chunk * SPADD_SCAN_CHUNK + SPADD_SCAN_CHUNK, count);
        for (int64_t offset = chunk * SPADD_SCAN_CHUNK; offset < chunkEnd; offset += kScanTile) {
            const uint32_t width = static_cast<uint32_t>(MinInt64(chunkEnd - offset, kScanTile));
            AscendC::DataCopyPad(offTile, offsets[offset], BytesParams<int32_t>(width),
                                 LoadParams<int32_t>());
            Sync<AscendC::HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < width; ++i) {
                offTile.SetValue(i, offTile.GetValue(i) + base);
            }
            Sync<AscendC::HardEvent::S_MTE3>();
            AscendC::DataCopyPad(offsets[offset], offTile, BytesParams<int32_t>(width));
            Sync<AscendC::HardEvent::MTE3_S>();
            Sync<AscendC::HardEvent::S_MTE2>();
        }
    }
}

}  // namespace spadd_a2
}  // namespace opsgnn

#include "spadd_merge.h"
