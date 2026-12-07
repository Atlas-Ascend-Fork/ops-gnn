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

#include "csrmm_tiling.h"
#include <cstdint>
#include "kernel_operator.h"

namespace {

// Read one band entry from the GM band table into a local struct
// (field-wise scalar loads; __gm__ cannot bind to a local reference).
__aicore__ inline CsrMmBandEntry LoadBandEntry(
    const __gm__ CsrMmBandEntry* table, uint32_t idx)
{
    CsrMmBandEntry e;
    e.row = table[idx].row;
    e.wmin = table[idx].wmin;
    e.wmax = table[idx].wmax;
    e.bStart = table[idx].bStart;
    e.bLen = table[idx].bLen;
    e.aStart = table[idx].aStart;
    e.aLen = table[idx].aLen;
    e.isLastSeg = table[idx].isLastSeg;
    return e;
}

// Ordered-union helpers. The version-stamped marker array covers the output
// column space [0, N): visiting a column costs O(1) and the final row run is
// emitted by scanning the marker array once (deterministic ascending order).
__aicore__ inline void VisitCol(
    const AscendC::LocalTensor<uint32_t>& mark, uint32_t& len, uint32_t col,
    uint32_t rowId)
{
    if (mark.GetValue(col) != rowId) {
        mark.SetValue(col, rowId);
        ++len;
    }
}

// Fill-pass variant: first visit stores the value, later visits accumulate in
// arrival order (same as the reference implementation).
__aicore__ inline void VisitMerge(
    const AscendC::LocalTensor<uint32_t>& mark,
    const AscendC::LocalTensor<float>& vals, uint32_t col, float val,
    uint32_t rowId)
{
    if (mark.GetValue(col) != rowId) {
        mark.SetValue(col, rowId);
        vals.SetValue(col, val);
    } else {
        vals.SetValue(col, vals.GetValue(col) + val);
    }
}

// Row range (and band range) owned by one block unit.
struct CsrMmGroup {
    uint32_t b0 = 0;
    uint32_t b1 = 0;
    uint32_t rowStart = 0;
    uint32_t groupRows = 0;
};

// State and helpers shared by the count and fill passes: tiling fields, the
// B slices every segment reads, the band table and the group iteration. The
// derived pass supplies ProcessGroup(uint32_t).
template <typename Derived>
class CsrMmKernelBase {
public:
    __aicore__ inline void InitBase(GM_ADDR bIndptr, GM_ADDR bIndices,
                                    GM_ADDR bandTable, GM_ADDR groupOffsets,
                                    GM_ADDR tiling)
    {
        const __gm__ CsrMmTilingData* t = (const __gm__ CsrMmTilingData*)tiling;
        numRows_ = t->numRows;
        numInner_ = t->numInner;
        nnzA_ = t->nnzA;
        nnzB_ = t->nnzB;
        numGroups_ = t->numGroups;
        ubAvailable_ = t->ubAvailable;
        bandRowsCap_ = t->bandRowsCap;
        wspanCap_ = t->wspanCap;
        bLenCap_ = t->bLenCap;
        aChunkElems_ = t->aChunkElems;
        numCols_ = t->numCols;
        bIndptrGm_.SetGlobalBuffer((__gm__ int32_t*)bIndptr, numInner_ + 1);
        bIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)bIndices, nnzB_);
        bandTable_ = (const __gm__ CsrMmBandEntry*)bandTable;
        groupOffsets_ = (const __gm__ uint32_t*)groupOffsets;
    }

    __aicore__ inline void Process()
    {
        if (!initialized_) return;
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        for (uint32_t g = blockIdx; g < numGroups_; g += blockNum) {
            static_cast<Derived*>(this)->ProcessGroup(g);
        }
    }

protected:
    __aicore__ inline uint32_t SharedUbBytes() const
    {
        return 4 * (wspanCap_ + 2) + 4 * bLenCap_;
    }

    __aicore__ inline void InitSharedBuffers(AscendC::TPipe* pipe)
    {
        pipe->InitBuffer(bIndptrBuf_, 4 * (wspanCap_ + 2));
        pipe->InitBuffer(bIndicesBuf_, 4 * bLenCap_);
    }

    __aicore__ inline bool ResolveGroup(uint32_t g, CsrMmGroup& grp) const
    {
        grp.b0 = groupOffsets_[g];
        grp.b1 = groupOffsets_[g + 1];
        if (grp.b0 >= grp.b1) return false;
        grp.rowStart = bandTable_[grp.b0].row;
        grp.groupRows = bandTable_[grp.b1 - 1].row - grp.rowStart + 1;
        return grp.groupRows != 0;
    }

    // Segment-level MTE2 for the B side: indptr window + indices slice.
    __aicore__ inline void LoadBSlice(const CsrMmBandEntry& e)
    {
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        const uint32_t wspan = e.wmax - e.wmin;
        AscendC::DataCopyExtParams cp{
            1, static_cast<uint32_t>((wspan + 2) * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(bIndptrBuf_.Get<int32_t>(), bIndptrGm_[e.wmin], cp,
                             pad);
        if (e.bLen == 0) return;
        AscendC::DataCopyExtParams cpIdx{
            1, static_cast<uint32_t>(e.bLen * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(bIndicesBuf_.Get<int32_t>(), bIndicesGm_[e.bStart],
                             cpIdx, pad);
    }

    // Advance to the next band segment; returns true when it belongs to the
    // same row.
    __aicore__ inline bool NextSegment(uint32_t& b, uint32_t bEnd,
                                       CsrMmBandEntry& e) const
    {
        const bool last = e.isLastSeg != 0;
        ++b;
        if (!last && b < bEnd) e = LoadBandEntry(bandTable_, b);
        return !last && b < bEnd;
    }

    AscendC::GlobalTensor<int32_t> bIndptrGm_, bIndicesGm_;
    AscendC::TBuf<AscendC::TPosition::VECIN> bIndptrBuf_, bIndicesBuf_;
    const __gm__ CsrMmBandEntry* bandTable_ = nullptr;
    const __gm__ uint32_t* groupOffsets_ = nullptr;
    uint32_t numRows_ = 0, numInner_ = 0, nnzA_ = 0, nnzB_ = 0;
    uint32_t numGroups_ = 0, ubAvailable_ = 0;
    uint32_t bandRowsCap_ = 0, wspanCap_ = 0, bLenCap_ = 0;
    uint32_t aChunkElems_ = 0, numCols_ = 0;
    bool initialized_ = false;
};

}  // namespace
